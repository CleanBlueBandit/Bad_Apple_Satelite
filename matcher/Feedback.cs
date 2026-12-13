using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using OpenCvSharp;

/// <summary>
/// Learning the weights from your ratings.
///
/// rate: a local web page shows a video frame and two candidate crops for it;
/// you click the better one (or "same"). Every click is appended to
/// output/data/feedback.jsonl, with the crops identified by tile and position, so the
/// ratings stay usable when new score parts are added later.
///
/// learn: pairwise logistic regression (Bradley-Terry). Each part score
/// (ncc, fit, clutter, tone) is a feature; the model says
///   P(A preferred over B) = sigmoid(theta . (parts(A) - parts(B)))
/// and theta (kept >= 0) is fitted to the clicks, pulled gently towards the
/// weights you are using now so a handful of clicks can't swing it wildly.
/// The weights are theta rescaled; they plug straight into match (--learned).
///
/// Candidates come from output/data/matches.csv (top 16 per frame
/// for each weight setting you've run), so pairs differ in interesting ways.
/// Pairs are chosen where the current fit is least sure and the two crops
/// differ most: those clicks teach the most.
/// </summary>
static class Feedback
{
    internal static string VotesPath => Path.Combine(Paths.Data, "feedback.jsonl");
    internal static string LearnedPath => Path.Combine(Paths.Data, "learned_weights.txt");
    internal static readonly string[] Names = Weights.AllNames;
    internal const int NP = 5;         // ncc, edge, tone, shape, then the extra (contrast; see Extras) = Weights.AllNames
    internal const int Core = Weights.CoreCount;   // the first four must stay >= 0; extras may be negative
    /// <summary>Edge weight used when a learned-weights file predates the edge part.</summary>
    internal const double EdgeSeed = 0.5;
    /// <summary>Shape weight used when a learned-weights file predates the shape part.</summary>
    internal const double ShapeSeed = 2;
    const double Beta0 = 1.0986 / 3;   // prior: a 3-point gap in combined score = 75% sure (ln 3 / 3)
    const double Lambda = 60;           // pull towards the prior (roughly 5 clicks' worth)

    // ---------------- crops and their part scores ----------------

    public record CropRef(string Tile, int T, int X, int Y, int W);
    internal record Vote(int Frame, CropRef A, CropRef B, string Choice, string Time);

    /// <summary>Index access and part scores for (frame, crop) pairs.</summary>
    internal sealed class Scorer : IDisposable
    {
        public readonly Matcher.FrameSet Frames;
        public readonly CropMeta[] Metas;
        public readonly string[] Tiles;
        readonly FileStream featFs, maskFs;
        readonly byte[] feat = new byte[Features.D], packed = new byte[Outline.MaskBytes];
        readonly Matcher.Scratch scratch = new();
        readonly Dictionary<int, (float[] e, double ff)?> frameEdges = new();
        readonly Dictionary<(int, int), double[]?> cache = new();
        readonly Dictionary<int, Refine.HiShape?> frameHi = new();
        readonly Dictionary<(int, int), float> shapes = new();

        public Scorer()
        {
            Tiles = File.ReadAllLines(Paths.TileList);
            Metas = MemoryMarshal.Cast<byte, CropMeta>(File.ReadAllBytes(Paths.Meta)).ToArray();
            Frames = Matcher.LoadFrames();
            featFs = new FileStream(Paths.Feats, FileMode.Open, FileAccess.Read, FileShare.Read);
            maskFs = new FileStream(Paths.Masks, FileMode.Open, FileAccess.Read, FileShare.Read);
        }

        static long Key(int tile, int t, int x, int y, int w) =>
            ((long)tile << 40) | ((long)t << 36) | ((long)x << 24) | ((long)y << 12) | (uint)w;

        /// <summary>Crop ids for the given references (missing ones are left out).</summary>
        public Dictionary<CropRef, int> Resolve(IEnumerable<CropRef> refs)
        {
            var tileId = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < Tiles.Length; i++) tileId[Tiles[i]] = i;
            var want = new Dictionary<long, CropRef>();
            foreach (var r in refs.Distinct())
                if (tileId.TryGetValue(r.Tile, out int ti)) want[Key(ti, r.T, r.X, r.Y, r.W)] = r;
            var res = new Dictionary<CropRef, int>();
            for (int i = 0; i < Metas.Length && res.Count < want.Count; i++)
            {
                ref var m = ref Metas[i];
                if (want.TryGetValue(Key(m.Tile, m.Transform, m.X, m.Y, m.W), out var r)) res.TryAdd(r, i);
            }
            return res;
        }

        public CropRef Ref(int id) { var m = Metas[id]; return new CropRef(Tiles[m.Tile], m.Transform, m.X, m.Y, m.W); }

        /// <summary>
        /// Measures the shape part for (frame, crop) pairs, all cores, each tile decoded
        /// once. The crop is scored as the index cut it (no refine adjustment), at 96x72.
        /// </summary>
        public void PrepareShapes(IEnumerable<(int f, int id)> pairs)
        {
            var need = pairs.Distinct().Where(p => !shapes.ContainsKey(p)).ToList();
            foreach (var f in need.Select(p => p.f).Distinct())
                if (!frameHi.ContainsKey(f)) frameHi[f] = Refine.FrameHiShape(Frames, f);
            var todo = need.Where(p => frameHi[p.f] != null).ToList();
            if (todo.Count == 0) return;
            var sw = Stopwatch.StartNew();
            var res = new System.Collections.Concurrent.ConcurrentDictionary<(int, int), float>();
            Parallel.ForEach(todo.GroupBy(p => Metas[p.id].Tile), g =>
            {
                using var img = Cv2.ImRead(Path.Combine(Paths.Root, Tiles[g.Key]), ImreadModes.Grayscale);
                if (img.Empty()) return;
                var trans = new Dictionary<int, Mat>();
                using var small = new Mat(); using var blur = new Mat(); using var bin = new Mat();
                foreach (var (f, id) in g)
                {
                    var m = Metas[id];
                    if (!trans.TryGetValue(m.Transform, out var t)) trans[m.Transform] = t = Features.Transform(img, m.Transform);
                    using var roi = new Mat(t, new Rect(m.X, m.Y, m.W, m.Hgt));
                    Cv2.Resize(roi, small, new Size(Matcher.HiW, Matcher.HiH), 0, 0, InterpolationFlags.Area);
                    res[(f, id)] = Refine.ShapeIoU(frameHi[f]!, small, blur, bin);
                }
                foreach (var t in trans.Values) t.Dispose();
            });
            foreach (var kv in res) shapes[kv.Key] = kv.Value;
            if (todo.Count > 50)
                Console.WriteLine($"Shape scores for {todo.Count:N0} crops ({todo.Select(p => Metas[p.id].Tile).Distinct().Count():N0} images) in {sw.Elapsed.TotalSeconds:F1}s.");
        }

        /// <summary>
        /// ncc, edge, tone, shape, contrast in percent; null if the pair can't be scored.
        /// shape is neutral (Refine.ShapeNeutral) when the frame has no main shape, so it
        /// can't change which crop wins there.
        /// </summary>
        public double[]? Parts(int f, int id)
        {
            if (cache.TryGetValue((f, id), out var hit)) return hit;
            if (!frameEdges.TryGetValue(f, out var fe))
            {
                var e = new float[Features.D];
                double ff = EdgeScore.FrameMap(Frames, f, e, new float[Features.D]);
                frameEdges[f] = fe = ff >= EdgeScore.MinEnergy ? (e, ff) : null;
            }
            double[]? res = null;
            var m = Metas[id];
            if (fe != null && m.Std >= Features.ContrastFloor && m.Scale != 0)
            {
                featFs.Seek((long)id * Features.D, SeekOrigin.Begin); featFs.ReadExactly(feat);
                maskFs.Seek((long)id * Outline.MaskBytes, SeekOrigin.Begin); maskFs.ReadExactly(packed);
                var p = Matcher.PartScores(Frames, f, fe.Value.e, fe.Value.ff, m, feat, packed, scratch, out _);
                if (!float.IsNaN(p[1]))
                {
                    res = p.Select(v => (double)v).ToArray();
                    if (!shapes.ContainsKey((f, id))) PrepareShapes(new[] { (f, id) });
                    res[Weights.ShapeIndex] = shapes.TryGetValue((f, id), out float s) ? s : Refine.ShapeNeutral;
                }
            }
            return cache[(f, id)] = res;
        }

        public void Dispose() { featFs.Dispose(); maskFs.Dispose(); }
    }

    /// <summary>Candidate crops per frame, from matches.csv.</summary>
    static Dictionary<int, List<CropRef>> LoadCandidates()
    {
        var res = new Dictionary<int, HashSet<CropRef>>();
        var files = File.Exists(Paths.Matches) ? new[] { Paths.Matches } : Array.Empty<string>();
        foreach (var file in files)
            foreach (var line in File.ReadLines(file).Skip(1))
            {
                var p = line.Split(',');
                if (p.Length < 10 || p[3] == "1") continue;   // flat frames have no shape to judge
                int f = int.Parse(p[0]);
                var r = new CropRef(p[4], int.Parse(p[5]), int.Parse(p[6]), int.Parse(p[7]), int.Parse(p[8]));
                if (!res.TryGetValue(f, out var set)) res[f] = set = new();
                set.Add(r);
            }
        Console.WriteLine($"Candidates from matches.csv: {res.Values.Sum(s => s.Count):N0} crops for {res.Count:N0} frames.");
        return res.ToDictionary(kv => kv.Key, kv => kv.Value.ToList());
    }

    // ---------------- the model ----------------

    /// <summary>Weights in use now (from matches.csv's method name), the prior for learning.</summary>
    internal static double[] CurrentWeights()
    {
        try
        {
            var line = File.ReadLines(Paths.Matches).Skip(1).First();
            var w = Weights.Parse(line.Split(',')[10]);   // e.g. n2-o1-t0 or n2-f0.3-c1-t0-co0.5
            if (w != null && w.Sum > 0) return w.ToArray().Select(v => (double)v).ToArray();
        }
        catch { }
        return new Weights(2, 1, 0).ToArray().Select(v => (double)v).ToArray();
    }

    internal static double[] Prior(double[] w) { double s = w.Take(Core).Sum(); return w.Select(x => Beta0 * x / s).ToArray(); }

    internal static double Sigmoid(double z) => 1 / (1 + Math.Exp(-z));

    /// <summary>
    /// Penalised pairwise logistic regression, core theta >= 0. Projected Newton
    /// with an active set and a backtracking line search: every accepted step
    /// lowers the (convex) objective, so it settles instead of overshooting.
    /// </summary>
    internal static double[] Fit(List<(double[] d, double y)> data, double[] prior)
    {
        double Objective(double[] t)
        {
            double f = 0;
            for (int i = 0; i < NP; i++) f += Lambda * (t[i] - prior[i]) * (t[i] - prior[i]);
            foreach (var (d, y) in data)
            {
                double z = 0; for (int i = 0; i < NP; i++) z += t[i] * d[i];
                f += (z > 0 ? z + Math.Log(1 + Math.Exp(-z)) : Math.Log(1 + Math.Exp(z))) - y * z;   // log(1 + e^z) - y z
            }
            return f;
        }

        var th = (double[])prior.Clone();
        for (int i = 0; i < Core; i++) th[i] = Math.Max(0, th[i]);
        double fCur = Objective(th);
        for (int it = 0; it < 200; it++)
        {
            var g = new double[NP]; var H = new double[NP, NP];
            for (int i = 0; i < NP; i++) { g[i] = 2 * Lambda * (th[i] - prior[i]); H[i, i] = 2 * Lambda; }
            foreach (var (d, y) in data)
            {
                double z = 0; for (int i = 0; i < NP; i++) z += th[i] * d[i];
                double p = Sigmoid(z), wgt = p * (1 - p);
                for (int i = 0; i < NP; i++)
                {
                    g[i] += (p - y) * d[i];
                    for (int j = 0; j < NP; j++) H[i, j] += wgt * d[i] * d[j];
                }
            }
            // A core weight sitting at 0 that wants to go lower stays fixed this step.
            var free = Enumerable.Range(0, NP).Where(i => i >= Core || th[i] > 1e-12 || g[i] < 0).ToArray();
            var Hf = new double[free.Length, free.Length];
            for (int a = 0; a < free.Length; a++)
                for (int b = 0; b < free.Length; b++) Hf[a, b] = H[free[a], free[b]];
            var sf = Solve(Hf, free.Select(i => g[i]).ToArray());
            var step = new double[NP];
            for (int a = 0; a < free.Length; a++) step[free[a]] = sf[a];

            double alpha = 1, fNew;
            double[] next;
            while (true)
            {
                next = new double[NP];
                double decrease = 0;
                for (int i = 0; i < NP; i++)
                {
                    next[i] = th[i] - alpha * step[i];
                    if (i < Core) next[i] = Math.Max(0, next[i]);
                    decrease += g[i] * (th[i] - next[i]);
                }
                fNew = Objective(next);
                if (fNew <= fCur - 1e-4 * decrease || alpha < 1e-8) break;
                alpha /= 2;
            }
            if (!(fNew < fCur)) break;              // no further improvement
            bool done = fCur - fNew < 1e-10;
            th = next; fCur = fNew;
            if (done) break;
        }
        return th;
    }

    static double[] Solve(double[,] A, double[] b)
    {
        int n = b.Length; var M = (double[,])A.Clone(); var x = (double[])b.Clone();
        for (int c = 0; c < n; c++)
        {
            int p = c; for (int r = c + 1; r < n; r++) if (Math.Abs(M[r, c]) > Math.Abs(M[p, c])) p = r;
            for (int k = 0; k < n; k++) (M[c, k], M[p, k]) = (M[p, k], M[c, k]);
            (x[c], x[p]) = (x[p], x[c]);
            for (int r = c + 1; r < n; r++)
            {
                double f = M[r, c] / M[c, c];
                for (int k = c; k < n; k++) M[r, k] -= f * M[c, k];
                x[r] -= f * x[c];
            }
        }
        for (int r = n - 1; r >= 0; r--)
        {
            for (int k = r + 1; k < n; k++) x[r] -= M[r, k] * x[k];
            x[r] /= M[r, r];
        }
        return x;
    }

    /// <summary>theta -> weights with the same total as the current ones.</summary>
    /// <summary>theta -> weights whose core part has the given total (extras scaled the same way).</summary>
    internal static double[] ToWeights(double[] th, double total)
    {
        double s = th.Take(Core).Sum();
        return s <= 0 ? new double[NP] : th.Select(x => Math.Round(x / s * total, 2)).ToArray();
    }

    internal static string WeightText(double[] w) => string.Join(", ", Names.Select((n, i) => (n, i))
        .Where(p => p.i < Core || Math.Abs(w[p.i]) >= 0.005)
        .Select(p => $"{p.n} {w[p.i].ToString("0.##", CultureInfo.InvariantCulture)}"));

    internal static List<Vote> LoadVotes() => File.Exists(VotesPath)
        ? File.ReadLines(VotesPath).Where(l => l.Trim().Length > 0).Select(l => JsonSerializer.Deserialize<Vote>(l)!).ToList()
        : new();

    internal static List<(double[] d, double y)> VoteData(List<Vote> votes, Scorer sc)
    {
        var ids = sc.Resolve(votes.SelectMany(v => new[] { v.A, v.B }));
        sc.PrepareShapes(votes.SelectMany(v => new[] { v.A, v.B }.Where(ids.ContainsKey).Select(r => (v.Frame, ids[r]))));
        var data = new List<(double[], double)>();
        foreach (var v in votes)
        {
            if (!ids.TryGetValue(v.A, out int a) || !ids.TryGetValue(v.B, out int b)) continue;
            var pa = sc.Parts(v.Frame, a); var pb = sc.Parts(v.Frame, b);
            if (pa == null || pb == null) continue;
            double y = v.Choice switch { "a" => 1, "b" => 0, _ => 0.5 };
            data.Add((pa.Zip(pb, (x, z) => x - z).ToArray(), y));
        }
        return data;
    }

    // ---------------- learn ----------------

    public static void Learn()
    {
        var votes = LoadVotes();
        if (votes.Count == 0) { Console.WriteLine($"No ratings yet ({VotesPath}). Run rate first."); return; }
        using var sc = new Scorer();
        var data = VoteData(votes, sc);
        var cur = CurrentWeights(); var prior = Prior(cur);
        Console.WriteLine($"{data.Count} usable ratings ({data.Count(d => d.y == 0.5)} 'same').");

        // 5-fold cross-validation: how often do the fitted weights agree with
        // clicks they were not fitted on, versus the weights you use now?
        var decided = Enumerable.Range(0, data.Count).Where(i => data[i].y != 0.5).ToList();
        if (decided.Count >= 20)
        {
            var rnd = new Random(1);
            var order = Enumerable.Range(0, data.Count).OrderBy(_ => rnd.Next()).ToList();
            int agreeNew = 0, agreeCur = 0, n = 0;
            for (int fold = 0; fold < 5; fold++)
            {
                var train = order.Where((_, k) => k % 5 != fold).Select(i => data[i]).ToList();
                var th = Fit(train, prior);
                foreach (var i in order.Where((_, k) => k % 5 == fold))
                {
                    var (d, y) = data[i];
                    if (y == 0.5) continue;
                    double zNew = 0, zCur = 0;
                    for (int k = 0; k < NP; k++) { zNew += th[k] * d[k]; zCur += prior[k] * d[k]; }
                    if ((zNew > 0) == (y == 1)) agreeNew++;
                    if ((zCur > 0) == (y == 1)) agreeCur++;
                    n++;
                }
            }
            Console.WriteLine($"On ratings held out from fitting: learned weights agree with you {100.0 * agreeNew / n:F0}% " +
                              $"of the time, your current weights {100.0 * agreeCur / n:F0}% ({n} ratings).");
        }
        else Console.WriteLine("(Fewer than 20 decided ratings: no held-out check yet; rate some more for that.)");

        var w = ToWeights(Fit(data, prior), cur.Take(Core).Sum());
        Console.WriteLine($"Current weights: {WeightText(cur)}");
        Console.WriteLine($"Learned weights: {WeightText(w)}");
        SaveLearned(w, data.Count);
        Console.WriteLine($"Saved to {LearnedPath}. Use them with:  dotnet run -c Release -- match --learned");
        Console.WriteLine("  (same as  " + string.Join(" ", Names.Select((n, i) => (n, i)).Where(p => p.i < Core || w[p.i] != 0)
            .Select(p => $"--w-{p.n} {w[p.i].ToString(CultureInfo.InvariantCulture)}")) + ")");
    }

    internal static void SaveLearned(double[] w, int ratings)
    {
        File.WriteAllText(LearnedPath,
            $"# learned from {ratings} ratings on {DateTime.Now:yyyy-MM-dd HH:mm}; use with  match --learned\n" +
            string.Join(" ", Names.Select((n, i) => $"{n} {w[i].ToString(CultureInfo.InvariantCulture)}")) + "\n");
    }

    public static Weights LoadLearned()
    {
        if (!File.Exists(LearnedPath)) throw new Exception($"No learned weights yet ({LearnedPath}). Run tune first.");
        var line = File.ReadLines(LearnedPath).First(l => !l.StartsWith('#') && l.Trim().Length > 0);
        var p = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        // Missing ones count as 0, except edge: files from before the edge part
        // (with fit/clutter instead) start it at EdgeSeed so tune can judge it.
        var v = Names.Select(n => Array.IndexOf(p, n) is int i && i >= 0 && i + 1 < p.Length
            ? double.Parse(p[i + 1], CultureInfo.InvariantCulture) : 0.0).ToArray();
        if (Array.IndexOf(p, "edge") < 0)
        {
            v[1] = EdgeSeed;
            Console.WriteLine($"({Path.GetFileName(LearnedPath)} is from before the edge part; starting edge at {EdgeSeed}. Run tune to learn it.)");
        }
        if (Array.IndexOf(p, "shape") < 0)
        {
            v[Weights.ShapeIndex] = ShapeSeed;
            Console.WriteLine($"({Path.GetFileName(LearnedPath)} is from before the shape part; starting shape at {ShapeSeed}. Run tune to learn it.)");
        }
        var w = Weights.FromArray(v);
        Console.WriteLine($"Using learned weights: {w}");
        return w;
    }

    // ---------------- rate: the local web page ----------------

    public static void Rate(int port)
    {
        using var sc = new Scorer();
        var refs = LoadCandidates();
        var ids = sc.Resolve(refs.Values.SelectMany(x => x));
        sc.PrepareShapes(refs.SelectMany(kv => kv.Value.Where(ids.ContainsKey).Select(r => (kv.Key, ids[r]))));
        // Per frame: candidate crop ids with their part scores.
        var cands = new Dictionary<int, List<(int id, double[] parts)>>();
        foreach (var (f, list) in refs)
        {
            var l = new List<(int, double[])>();
            foreach (var r in list)
                if (ids.TryGetValue(r, out int id) && sc.Parts(f, id) is { } p) l.Add((id, p));
            if (l.Select(c => sc.Metas[c.Item1].Tile).Distinct().Count() >= 2) cands[f] = l;
        }
        var frames = cands.Keys.ToArray();
        Console.WriteLine($"{frames.Length:N0} frames have at least two candidates from different images.");
        if (frames.Length == 0)
        {
            Console.WriteLine("Nothing to rate: the rating page picks its pairs from output\\data\\matches.csv, " +
                              "and there is none. Run match first, e.g.:");
            Console.WriteLine("  dotnet run -c Release -- match --w-ncc 2 --w-edge 1");
            Console.WriteLine("  dotnet run -c Release -- match --w-ncc 1 --w-edge 0.2 --w-tone 1");
            Console.WriteLine("  dotnet run -c Release -- match --w-ncc 1 --w-edge 2");
            return;
        }

        var votes = LoadVotes();
        var cur = CurrentWeights(); var prior = Prior(cur);
        var data = VoteData(votes, sc);
        var theta = Fit(data, prior);
        var seen = new HashSet<(int, int, int)>(votes.Count);
        var rnd = new Random();
        var pending = new Dictionary<int, (int f, int a, int b)>();
        int nextPair = 1;

        (int f, int a, int b) Choose()
        {
            // Look at a few random frames; take the pair the model is least sure
            // about, weighted by how different the two crops are.
            (int, int, int) best = default; double bestU = -1;
            for (int tries = 0; tries < 6; tries++)
            {
                int f = frames[rnd.Next(frames.Length)];
                var c = cands[f];
                for (int i = 0; i < c.Count; i++)
                    for (int j = i + 1; j < c.Count; j++)
                    {
                        if (sc.Metas[c[i].id].Tile == sc.Metas[c[j].id].Tile) continue;
                        if (seen.Contains((f, Math.Min(c[i].id, c[j].id), Math.Max(c[i].id, c[j].id)))) continue;
                        double z = 0, dist = 0;
                        for (int k = 0; k < NP; k++)
                        {
                            double d = c[i].parts[k] - c[j].parts[k];
                            z += theta[k] * d; dist += d * d;
                        }
                        double p = Sigmoid(z);
                        double u = p * (1 - p) * Math.Sqrt(dist) * (0.75 + 0.5 * rnd.NextDouble());
                        if (u > bestU) { bestU = u; best = (f, c[i].id, c[j].id); }
                    }
            }
            if (bestU < 0)   // every pair in the frames looked at has been rated already
            {
                seen.Clear();
                return Choose();
            }
            // Random left/right, so position can't bias the result.
            return rnd.Next(2) == 0 ? best : (best.Item1, best.Item3, best.Item2);
        }

        using var images = new Images(sc);

        string Status() => $"{votes.Count} ratings saved · current fit: {WeightText(ToWeights(theta, cur.Take(Core).Sum()))}";

        var url = $"http://localhost:{port}/";
        using var listener = new HttpListener();
        listener.Prefixes.Add(url);
        listener.Start();
        Console.WriteLine($"Rating page: {url}   (Ctrl+C to stop; every click is saved straight away)");
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; listener.Stop(); };
        if (Environment.GetEnvironmentVariable("NOOPEN") == null)
            try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); } catch { }

        var json = new JsonSerializerOptions();
        while (listener.IsListening)
        {
            HttpListenerContext ctx;
            try { ctx = listener.GetContext(); } catch (HttpListenerException) { break; } catch (ObjectDisposedException) { break; }
            var req = ctx.Request; var res = ctx.Response;
            try
            {
                var path = req.Url!.AbsolutePath;
                byte[] body; string type = "application/json";
                if (path == "/") { body = Encoding.UTF8.GetBytes(Page); type = "text/html; charset=utf-8"; }
                else if (path == "/next")
                {
                    var (f, a, b) = Choose();
                    int pid = nextPair++;
                    pending[pid] = (f, a, b);
                    body = JsonSerializer.SerializeToUtf8Bytes(new { pair = pid, frame = f, a, b, status = Status() });
                }
                else if (path.StartsWith("/frame/")) { body = images.FrameJpg(int.Parse(path[7..^4])); type = "image/jpeg"; }
                else if (path.StartsWith("/crop/")) { body = images.CropJpg(int.Parse(path[6..^4])); type = "image/jpeg"; }
                else if (path == "/vote" && req.HttpMethod == "POST")
                {
                    using var r = new StreamReader(req.InputStream);
                    var v = JsonDocument.Parse(r.ReadToEnd()).RootElement;
                    int pid = v.GetProperty("pair").GetInt32();
                    string choice = v.GetProperty("choice").GetString()!;
                    if (pending.Remove(pid, out var pr) && choice is "a" or "b" or "same")
                    {
                        var vote = new Vote(pr.f, sc.Ref(pr.a), sc.Ref(pr.b), choice, DateTime.Now.ToString("s"));
                        File.AppendAllText(VotesPath, JsonSerializer.Serialize(vote) + "\n");
                        votes.Add(vote);
                        seen.Add((pr.f, Math.Min(pr.a, pr.b), Math.Max(pr.a, pr.b)));
                        var pa = sc.Parts(pr.f, pr.a)!; var pb = sc.Parts(pr.f, pr.b)!;
                        data.Add((pa.Zip(pb, (x, z) => x - z).ToArray(), choice switch { "a" => 1, "b" => 0, _ => 0.5 }));
                        theta = Fit(data, prior);
                        Console.WriteLine($"  {Status()}");
                    }
                    body = JsonSerializer.SerializeToUtf8Bytes(new { ok = true });
                }
                else { res.StatusCode = 404; body = Array.Empty<byte>(); }
                res.ContentType = type;
                res.Headers["Cache-Control"] = "no-store";
                res.OutputStream.Write(body);
            }
            catch (Exception e) { Console.WriteLine($"  request failed: {e.Message}"); res.StatusCode = 500; }
            finally { try { res.Close(); } catch { } }
        }
        Console.WriteLine($"Stopped. {votes.Count} ratings in {VotesPath}. Run learn to fit the weights.");
    }

    /// <summary>JPEGs of video frames and crops for the rating pages.</summary>
    internal sealed class Images : IDisposable
    {
        readonly Scorer sc;
        readonly VideoCapture video = new(Paths.Video);
        readonly Dictionary<string, Mat> tiles = new();
        static readonly Size Size = new(480, 360);
        public Images(Scorer sc) => this.sc = sc;

        Mat TileImage(string tile, int t)
        {
            var key = $"{tile}|{t}";
            if (tiles.TryGetValue(key, out var m)) return m;
            if (tiles.Count > 32) { foreach (var v in tiles.Values) v.Dispose(); tiles.Clear(); }
            using var img = Cv2.ImRead(Path.Combine(Paths.Root, tile), ImreadModes.Color);
            return tiles[key] = Features.Transform(img, t);
        }

        public byte[] FrameJpg(int f)
        {
            video.Set(VideoCaptureProperties.PosFrames, f);
            using var fr = new Mat(); video.Read(fr);
            using var small = new Mat(); Cv2.Resize(fr, small, Size, 0, 0, InterpolationFlags.Area);
            return small.ImEncode(".jpg", new ImageEncodingParam(ImwriteFlags.JpegQuality, 92));
        }

        public byte[] CropJpg(int id)
        {
            var m = sc.Metas[id];
            var t = TileImage(sc.Tiles[m.Tile], m.Transform);
            using var roi = new Mat(t, new Rect(m.X, m.Y, m.W, m.Hgt));
            using var small = new Mat(); Cv2.Resize(roi, small, Size, 0, 0, InterpolationFlags.Area);
            return small.ImEncode(".jpg", new ImageEncodingParam(ImwriteFlags.JpegQuality, 92));
        }

        public void Dispose() { video.Dispose(); foreach (var v in tiles.Values) v.Dispose(); }
    }

    const string Page = """
<!doctype html><html><head><meta charset="utf-8"><title>Rate matches</title>
<style>
 body{background:#1b1b1b;color:#ddd;font:15px system-ui,sans-serif;margin:0;padding:18px;text-align:center}
 .row{display:flex;gap:14px;justify-content:center;align-items:flex-start;margin:10px 0}
 figure{margin:0;width:31vw;max-width:480px}
 img{width:100%;aspect-ratio:4/3;background:#000;display:block;border:3px solid transparent;border-radius:4px}
 figure.pick img{cursor:pointer} figure.pick img:hover{border-color:#6c6}
 figcaption{margin-top:6px;color:#aaa}
 button{font:15px system-ui;background:#333;color:#eee;border:1px solid #555;border-radius:6px;padding:9px 18px;margin:4px;cursor:pointer}
 button:hover{background:#444} #status{color:#888;font-size:13px;margin-top:14px} kbd{background:#333;border-radius:3px;padding:1px 5px}
 h1{font-size:17px;font-weight:600;margin:4px 0 2px} p.hint{color:#999;margin:0 0 6px}
</style></head><body>
<h1>Which satellite crop matches the frame better?</h1>
<p class="hint">Click a crop, or <kbd>1</kbd> left · <kbd>2</kbd> right · <kbd>space</kbd> about the same · <kbd>s</kbd> skip</p>
<div class="row">
 <figure><img id="f"><figcaption id="fc">frame</figcaption></figure>
 <figure class="pick"><img id="a" onclick="vote('a')"><figcaption>1 · left</figcaption></figure>
 <figure class="pick"><img id="b" onclick="vote('b')"><figcaption>2 · right</figcaption></figure>
</div>
<button onclick="vote('a')">Left is better</button><button onclick="vote('same')">About the same</button>
<button onclick="vote('b')">Right is better</button><button onclick="next()">Skip</button>
<div id="status"></div>
<script>
let cur=null, busy=false;
async function next(){busy=true;const r=await fetch('/next');cur=await r.json();
 document.getElementById('f').src='/frame/'+cur.frame+'.jpg';
 document.getElementById('a').src='/crop/'+cur.a+'.jpg';
 document.getElementById('b').src='/crop/'+cur.b+'.jpg';
 document.getElementById('fc').textContent='frame '+cur.frame;
 document.getElementById('status').textContent=cur.status;busy=false;}
async function vote(c){if(!cur||busy)return;busy=true;
 await fetch('/vote',{method:'POST',body:JSON.stringify({pair:cur.pair,choice:c})});next();}
document.addEventListener('keydown',e=>{if(e.key==='1'||e.key==='ArrowLeft')vote('a');
 else if(e.key==='2'||e.key==='ArrowRight')vote('b');else if(e.key===' '){e.preventDefault();vote('same');}
 else if(e.key==='s')next();});
next();
</script></body></html>
""";
}
