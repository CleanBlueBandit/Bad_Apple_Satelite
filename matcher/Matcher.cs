using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using OpenCvSharp;

/// <summary>
/// Weights of the parts of the combined matching score: four core parts
/// (ncc, edge, tone, shape; the matching score is their weighted average) and the
/// extras (see Extras), which only change the ranking and may be negative.
/// shape is only measured by refine (see Refine.ShapeIoU); the search uses the
/// other three. (Shape comes last in the constructor so older calls keep working.)
/// </summary>
record Weights(float Ncc, float Edge, float Tone, float Contrast = 0, float Shape = 0)
{
    /// <summary>All weight names in order: the four core parts, then Extras.Names.</summary>
    public static readonly string[] AllNames = { "ncc", "edge", "tone", "shape", "contrast" };
    public const int CoreCount = 4;
    public const int ShapeIndex = 3;
    static readonly string[] Codes = { "n", "e", "t", "s", "co" };

    /// <summary>Sum of the weights the search uses (ncc, edge, tone).</summary>
    public float Sum => Ncc + Edge + Tone;
    /// <summary>Sum of all core weights, shape included: refined matching scores are their weighted average.</summary>
    public float FullSum => Sum + Shape;
    public float[] Extra => new[] { Contrast };
    public bool HasExtra => Extra.Any(e => e != 0);
    public float[] ToArray() => new[] { Ncc, Edge, Tone, Shape, Contrast };
    public static Weights FromArray(IReadOnlyList<double> a)
    {
        float At(int i) => a.Count > i ? (float)a[i] : 0f;
        return new(At(0), At(1), At(2), Contrast: At(4), Shape: At(3));
    }

    static string Num(float v) => (v < 0 ? "m" : "") + Math.Abs(v).ToString("G", CultureInfo.InvariantCulture);

    /// <summary>File-name form, e.g. n2-e0.5-t0 or n2-e0.5-t1-com0.5 (m = minus).</summary>
    public string Name
    {
        get
        {
            var s = $"n{Num(Ncc)}-e{Num(Edge)}-t{Num(Tone)}";
            if (Shape != 0) s += $"-s{Num(Shape)}";
            var e = Extra;
            for (int i = 0; i < e.Length; i++) if (e[i] != 0) s += $"-{Codes[CoreCount + i]}{Num(e[i])}";
            return s;
        }
    }

    /// <summary>
    /// Reads a Name back. Older names with parts that no longer exist (outline
    /// o, f, c; brightness br, busyness bu, smoothness sm, sharpness sh) are read with those left out.
    /// </summary>
    public static Weights? Parse(string name)
    {
        var v = new double[AllNames.Length];
        foreach (var part in name.Split('-'))
        {
            if (part == "ref") continue;   // refined matches (Refine) use the same weights
            string? code = new[] { "br", "bu", "co", "sm", "sh", "s", "n", "e", "t", "o", "f", "c" }.FirstOrDefault(c => part.StartsWith(c));
            if (code == null) return null;
            var num = part[code.Length..];
            double sign = 1;
            if (num.StartsWith('m')) { sign = -1; num = num[1..]; }
            if (!double.TryParse(num, NumberStyles.Float, CultureInfo.InvariantCulture, out double x)) return null;
            if (code is "o" or "f" or "c" or "br" or "bu" or "sm" or "sh") continue;
            v[Array.IndexOf(Codes, code)] = x * sign;
        }
        return FromArray(v);
    }

    public override string ToString()
    {
        var s = string.Create(CultureInfo.InvariantCulture,
            $"brightness pattern (ncc) {Ncc:G}, edges {Edge:G}, tone {Tone:G}");
        if (Shape != 0) s += string.Create(CultureInfo.InvariantCulture, $", shape {Shape:G}");
        var e = Extra;
        for (int i = 0; i < e.Length; i++)
            if (e[i] != 0) s += string.Create(CultureInfo.InvariantCulture, $", {Extras.Names[i]} {e[i]:G}");
        return s;
    }
}

/// <summary>
/// For every video frame, finds the K best crops by a weighted mix of three scores,
/// each 0-100%:
///   ncc      brightness-pattern correlation (32x24): -1 = 0%, 0 = 50%, 1 = 100%
///   edge     the frame's edges are in the crop, at full strength (see EdgeScore)
///   tone     how much of the frame has the same tone: dark on black, light on white
/// combined = (wN*ncc + wE*edge + wT*tone) / (wN + wE + wT)
///
/// All three are linear in the crop's data, so the weighted sum is still one dot
/// product: the frame vector is the three parts side by side, each pre-multiplied
/// by its weight, and the crop vector the matching three parts. Parts with weight
/// 0 are left out entirely (faster). One AVX2 int16 kernel does the work, 2
/// frames x 4 crops at a time over all cores; crops stream from disk in chunks.
///
/// matches.csv gets the combined percentage plus each part separately (exact,
/// recomputed in floating point for the kept matches), to help tune the weights.
/// </summary>
static class Matcher
{
    internal const int K = 32;          // matches kept per frame (refine re-ranks them; --sequence chooses among them)
    const float ContrastFloor = Features.ContrastFloor;
    const float FlatFrameStd = 8f;      // frames this uniform are matched by brightness instead
    const int Block = 128;              // crops per work item (fits in L2 cache)
    const int D = Features.D;
    const int MD = Outline.MD;
    const float NccUnit = 1024f;        // crop ncc part stored as round(u * 1024)
    const float FrameQ = 16383f;        // frame vectors quantised to +-16383 (keeps int32 sums safe)

    public sealed class FrameSet
    {
        public int Count;
        public float[] Mean = [], Std = [], Scale = [];
        public sbyte[] Q = [];
        public byte[] Mask = [];        // Outline.MD per frame, 1 = white
        public byte[] Hi = [];          // HiSize per frame: the frame in grey at 96x72 (Refine's shape score)
    }

    public const int HiW = 96, HiH = 72, HiSize = HiW * HiH;

    public static FrameSet LoadFrames()
    {
        var sw = Stopwatch.StartNew();
        using var cap = new VideoCapture(Paths.Video);
        if (!cap.IsOpened()) throw new Exception($"Can't open {Paths.Video}");
        var mean = new List<float>(); var std = new List<float>(); var scale = new List<float>();
        var q = new List<sbyte>();
        var masks = new List<byte>();
        using var frame = new Mat();
        using var gray = new Mat();
        using var tmp = new Mat();
        var buf = new sbyte[D];
        var mbuf = new byte[MD];
        var hi = new List<byte>();
        var hbuf = new byte[HiSize];
        using var small = new Mat();
        while (cap.Read(frame) && !frame.Empty())
        {
            Cv2.CvtColor(frame, gray, ColorConversionCodes.BGR2GRAY);
            var (m, s, sc) = Features.Compute(gray, buf, tmp);
            mean.Add(m); std.Add(s); scale.Add(sc); q.AddRange(buf);
            Outline.MakeMask(gray, otsu: false, mbuf);
            masks.AddRange(mbuf);
            Cv2.Resize(gray, small, new Size(HiW, HiH), 0, 0, InterpolationFlags.Area);
            for (int y = 0; y < HiH; y++) Marshal.Copy(small.Ptr(y), hbuf, y * HiW, HiW);
            hi.AddRange(hbuf);
        }
        Console.WriteLine($"Read {mean.Count} frames in {sw.Elapsed.TotalSeconds:F1}s.");
        return new FrameSet
        {
            Count = mean.Count, Mean = [.. mean], Std = [.. std], Scale = [.. scale], Q = [.. q], Mask = [.. masks],
            Hi = [.. hi],
        };
    }

    internal sealed class TopK
    {
        public readonly float[] Score;
        public readonly int[] Id;
        readonly float[] min;
        readonly int[] minPos;

        public TopK(int frames)
        {
            Score = new float[frames * K]; Id = new int[frames * K];
            min = new float[frames]; minPos = new int[frames];
            Array.Fill(Score, float.NegativeInfinity); Array.Fill(Id, -1);
            Array.Fill(min, float.NegativeInfinity);
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        public void Offer(int f, float s, int id)
        {
            if (s <= min[f] || id < 0) return;
            int o = f * K;
            Score[o + minPos[f]] = s; Id[o + minPos[f]] = id;
            float m = float.PositiveInfinity; int mp = 0;
            for (int i = 0; i < K; i++)
                if (Score[o + i] < m) { m = Score[o + i]; mp = i; }
            min[f] = m; minPos[f] = mp;
        }

        public void MergeFrom(TopK other)
        {
            for (int f = 0; f < min.Length; f++)
                for (int i = 0; i < K; i++)
                    if (other.Id[f * K + i] >= 0) Offer(f, other.Score[f * K + i], other.Id[f * K + i]);
        }
    }

    /// <summary>Where each part sits in the vectors; parts with weight 0 have length 0.</summary>
    internal sealed class Layout
    {
        public readonly int OffN, OffE, OffT, OffX, Dim;
        public readonly bool N, E, T, X;

        public Layout(Weights w)
        {
            N = w.Ncc > 0; E = w.Edge > 0; T = w.Tone > 0; X = w.HasExtra;
            OffN = 0;
            OffE = OffN + (N ? D : 0);
            OffT = OffE + (E ? D : 0);
            OffX = OffT + (T ? MD : 0);
            Dim = OffX + (X ? Extras.Block : 0);   // each part is a multiple of 16
        }

        /// <summary>Whether crop features / masks have to be read for this layout.</summary>
        public bool NeedFeats => N || E || X;
        public bool NeedMasks => T;
    }

    /// <summary>Per-thread scratch buffers for building crop vectors and part scores.</summary>
    internal sealed class Scratch
    {
        public readonly byte[] Mask = new byte[MD];
        public readonly float[] E = new float[D], Tmp = new float[D];
    }

    public static void Run(Weights w, bool allowGpu = true)
    {
        if (!Avx2.IsSupported) throw new Exception("This kernel needs AVX2.");
        if (w.Ncc < 0 || w.Edge < 0 || w.Tone < 0 || w.Shape < 0 || w.Sum <= 0)
            throw new ArgumentException("The ncc, edge, tone and shape weights must be 0 or more, and ncc, edge and tone not all 0 " +
                                        "(contrast may be negative).");
        var L = new Layout(w);

        var tiles = File.ReadAllLines(Paths.TileList);
        var metas = MemoryMarshal.Cast<byte, CropMeta>(File.ReadAllBytes(Paths.Meta)).ToArray();
        int nCrops = (int)Math.Min(metas.Length, new FileInfo(Paths.Feats).Length / D);
        if (L.NeedMasks && (!File.Exists(Paths.Masks) || new FileInfo(Paths.Masks).Length / Outline.MaskBytes < nCrops))
            throw new Exception($"This index has no outline masks. Delete {Paths.Index} and run index again.");
        Console.WriteLine($"Weights: {w}. Index: {tiles.Length} tiles, {nCrops:N0} crops.");

        var frames = LoadFrames();

        // ---- frame vectors: three weighted parts, quantised per frame ----
        // Shaped frames go through the kernel. Near-uniform ones (all black /
        // white, or no edges when the edge part is used) are matched by
        // brightness instead.
        var shaped = Enumerable.Range(0, frames.Count).Where(f => IsShaped(frames, f, L.E)).ToArray();
        int nF = shaped.Length, nF2 = (nF + 1) & ~1;
        int dim = L.Dim;
        var F = GC.AllocateUninitializedArray<short>(nF2 * dim, pinned: true);
        Array.Clear(F);
        var fScale = new float[nF2];
        bool gpu = allowGpu && GpuScorer.Available();
        var Fx = gpu ? new float[nF2 * dim] : null;   // unquantised frame vectors for the GPU
        float constant = (w.Ncc + w.Edge + w.Tone) * 50f / w.Sum;  // the "50 +" parts of ncc, edge and tone
        var x = new float[dim];
        for (int i = 0; i < nF; i++)
        {
            int f = shaped[i];
            FrameVector(w, L, frames, f, x);
            float max = 0;
            foreach (var v in x) max = Math.Max(max, Math.Abs(v));
            if (max == 0) max = 1;
            for (int k = 0; k < dim; k++) F[i * dim + k] = (short)Math.Round(x[k] / max * FrameQ);
            fScale[i] = max / FrameQ;    // percent = constant + dot * fScale
            if (Fx != null) Array.Copy(x, 0, Fx, i * dim, dim);
        }
        Console.WriteLine($"{nF} frames with shapes, {frames.Count - nF} flat (black/white) frames.");

        if (gpu)
        {
            var g = RunGpu(L, Fx!, nF2, dim, metas, nCrops);
            WriteMatches(w, frames, shaped, g, Enumerable.Repeat(1f, nF2).ToArray(), constant, metas, nCrops, tiles);
            return;
        }
        Console.WriteLine("Matching on the CPU.");
        var global = RunCpu(L, F, nF2, dim, metas, nCrops);
        WriteMatches(w, frames, shaped, global, fScale, constant, metas, nCrops, tiles);
    }

    /// <summary>All frame rows of F (quantised) against every crop on the CPU, AVX2.</summary>
    static TopK RunCpu(Layout L, short[] F, int nF2, int dim, CropMeta[] metas, int nCrops)
    {
        // ---- stream crops through the kernel ----
        var global = new TopK(nF2);
        var sw = Stopwatch.StartNew();
        double macs = 0;
        int chunk = Math.Max(Block, (int)(120_000_000L / (dim * 2)) / Block * Block);   // ~240 MB of vectors
        var C = GC.AllocateUninitializedArray<short>((chunk + Block) * dim, pinned: true);
        var cScale = new float[chunk + Block];
        var cId = new int[chunk + Block];
        Array.Fill(cScale, 1f);
        using var featFs = new FileStream(Paths.Feats, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        using var maskFs = new FileStream(Paths.Masks, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        var featRaw = new byte[chunk * D];
        var maskRaw = new byte[chunk * Outline.MaskBytes];

        for (int start = 0; start < nCrops; start += chunk)
        {
            int n = Math.Min(chunk, nCrops - start);
            if (L.NeedFeats) { featFs.Seek((long)start * D, SeekOrigin.Begin); featFs.ReadExactly(featRaw, 0, n * D); }
            if (L.NeedMasks)
            {
                maskFs.Seek((long)start * Outline.MaskBytes, SeekOrigin.Begin);
                maskFs.ReadExactly(maskRaw, 0, n * Outline.MaskBytes);
            }
            Parallel.For(0, n, () => new Scratch(), (i, _, sc) =>
            {
                var dst = C.AsSpan(i * dim, dim);
                cId[i] = BuildCrop(L, metas[start + i], featRaw.AsSpan(i * D, D),
                                   maskRaw.AsSpan(i * Outline.MaskBytes, Outline.MaskBytes), sc, dst)
                    ? start + i : -1;
                return sc;
            }, _ => { });

            int ePad = (n + Block - 1) / Block * Block;
            Array.Clear(C, n * dim, (ePad - n) * dim);
            Array.Fill(cId, -1, n, ePad - n);

            Parallel.For(0, ePad / Block,
                () => new TopK(nF2),
                (b, _, local) => { Kernel(F, nF2, C, b * Block, cScale, cId, local, dim); return local; },
                local => { lock (global) global.MergeFrom(local); });

            macs += (double)nF2 * ePad * dim;
            Console.WriteLine($"  {Math.Min(start + n, nCrops):N0}/{nCrops:N0} crops, " +
                              $"{macs / sw.Elapsed.TotalSeconds / 1e9:F0} GMAC/s");
        }
        Console.WriteLine($"Matching done in {sw.Elapsed.TotalSeconds:F1}s.");
        return global;

    }

    /// <summary>Whether frame f is matched by shape (else by brightness): not near-uniform, and has edges when they count.</summary>
    internal static bool IsShaped(FrameSet frames, int f, bool needEdges) =>
        frames.Std[f] >= FlatFrameStd &&
        (!needEdges || EdgeScore.FrameMap(frames, f, new float[D], new float[D]) >= EdgeScore.MinEnergy);

    /// <summary>
    /// Frame f's vector for weights w: the parts side by side, each multiplied by
    /// its weight, so that dot(frame, crop) = combined percent minus a constant.
    /// </summary>
    internal static void FrameVector(Weights w, Layout L, FrameSet frames, int f, float[] x)
    {
        Array.Clear(x);
        if (L.N)
        {
            float c = w.Ncc * 50f / NccUnit / w.Sum, sc = frames.Scale[f];
            for (int k = 0; k < D; k++) x[L.OffN + k] = c * frames.Q[f * D + k] * sc;
        }
        if (L.E)
        {
            var e = new float[D];
            double ff = EdgeScore.FrameMap(frames, f, e, new float[D]);
            if (ff >= EdgeScore.MinEnergy)
            {
                float c = (float)(w.Edge * 50.0 / (ff * EdgeScore.Unit * w.Sum));
                for (int k = 0; k < D; k++) x[L.OffE + k] = c * e[k];
            }
        }
        if (L.T)
        {
            float c = w.Tone * 50f / MD / w.Sum;
            for (int k = 0; k < MD; k++) x[L.OffT + k] = frames.Mask[f * MD + k] != 0 ? c : -c;
        }
        if (L.X)
        {
            Extras.FrameBlock(w.Extra, w.Sum, x.AsSpan(L.OffX, Extras.Block));
        }
    }

    /// <summary>
    /// Top K crop ids for each row of X (rows x L.Dim floats, from FrameVector),
    /// on the GPU when possible. Used by tune to search many weight settings at once.
    /// </summary>
    internal static TopK Search(Layout L, float[] X, int rows, bool allowGpu, out CropMeta[] metas)
    {
        metas = MemoryMarshal.Cast<byte, CropMeta>(File.ReadAllBytes(Paths.Meta)).ToArray();
        int nCrops = (int)Math.Min(metas.Length, new FileInfo(Paths.Feats).Length / D);
        int dim = L.Dim, rows2 = (rows + 1) & ~1;
        var Fx = new float[rows2 * dim];
        Array.Copy(X, Fx, rows * dim);
        if (allowGpu && GpuScorer.Available()) return RunGpu(L, Fx, rows2, dim, metas, nCrops);
        var F = GC.AllocateUninitializedArray<short>(rows2 * dim, pinned: true);
        var fScale = new float[rows2];
        for (int i = 0; i < rows2; i++)
        {
            float max = 0;
            for (int k = 0; k < dim; k++) max = Math.Max(max, Math.Abs(Fx[i * dim + k]));
            if (max == 0) max = 1;
            for (int k = 0; k < dim; k++) F[i * dim + k] = (short)Math.Round(Fx[i * dim + k] / max * FrameQ);
        }
        Console.WriteLine("Matching on the CPU.");
        return RunCpu(L, F, rows2, dim, metas, nCrops);
    }

    /// <summary>
    /// GPU matching: the CPU builds crop vectors for the next chunk while the GPU
    /// scores the current one (double buffering).
    /// </summary>
    static TopK RunGpu(Layout L, float[] Fx, int nF2, int dim, CropMeta[] metas, int nCrops)
    {
        Console.WriteLine($"Matching on the GPU ({GpuScorer.DeviceName()}).");
        var sw = Stopwatch.StartNew();
        using var gpu = new GpuScorer(Fx, nF2, dim, K);
        int chunk = 16384;
        using var featFs = new FileStream(Paths.Feats, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        using var maskFs = new FileStream(Paths.Masks, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        var featRaw = new byte[chunk * D];
        var maskRaw = new byte[chunk * Outline.MaskBytes];
        var bufC = new[] { new short[chunk * dim], new short[chunk * dim] };
        var bufV = new[] { new bool[chunk], new bool[chunk] };
        double cpuWait = 0, macs = 0;

        int Build(int start, int b)
        {
            int n = Math.Min(chunk, nCrops - start);
            if (L.NeedFeats) { featFs.Seek((long)start * D, SeekOrigin.Begin); featFs.ReadExactly(featRaw, 0, n * D); }
            if (L.NeedMasks)
            {
                maskFs.Seek((long)start * Outline.MaskBytes, SeekOrigin.Begin);
                maskFs.ReadExactly(maskRaw, 0, n * Outline.MaskBytes);
            }
            var C = bufC[b]; var V = bufV[b];
            Parallel.For(0, n, () => new Scratch(), (i, _, sc) =>
            {
                V[i] = BuildCrop(L, metas[start + i], featRaw.AsSpan(i * D, D),
                                 maskRaw.AsSpan(i * Outline.MaskBytes, Outline.MaskBytes), sc, C.AsSpan(i * dim, dim));
                return sc;
            }, _ => { });
            return n;
        }

        int cur = 0;
        int nCur = nCrops > 0 ? Build(0, 0) : 0;
        int lastReport = 0;
        for (int start = 0; start < nCrops; start += chunk)
        {
            int next = start + chunk;
            var nextTask = next < nCrops ? Task.Run(() => Build(next, 1 - cur)) : null;
            gpu.Add(bufC[cur], nCur, dim, bufV[cur], start);
            macs += (double)nF2 * nCur * dim;
            if (nextTask != null)
            {
                var t0 = sw.Elapsed.TotalSeconds;
                nCur = nextTask.Result;
                cpuWait += sw.Elapsed.TotalSeconds - t0;
                cur = 1 - cur;
            }
            int done = Math.Min(next, nCrops);
            if (done - lastReport >= 250_000 || done == nCrops)
            {
                lastReport = done;
                Console.WriteLine($"  {done:N0}/{nCrops:N0} crops, {macs / sw.Elapsed.TotalSeconds / 1e12:F1} TMAC/s");
            }
        }
        var (score, id) = gpu.Result(nF2);
        if (GpuScorer.Prof) Console.WriteLine($"  GPU profile: upload {GpuScorer.TUp:F1}s, multiply {GpuScorer.TMul:F1}s, top-K {GpuScorer.TTop:F1}s");
        Console.WriteLine($"Matching done in {sw.Elapsed.TotalSeconds:F1}s " +
                          $"(of which {cpuWait:F1}s waiting for the CPU to prepare crops).");

        var top = new TopK(nF2);
        for (int f = 0; f < nF2; f++)
            for (int j = 0; j < K; j++)
                if (id[f * K + j] >= 0) top.Offer(f, score[f * K + j], (int)id[f * K + j]);
        return top;
    }

    /// <summary>One crop's vector. False when it can't take part (too flat, or no outline).</summary>
    static bool BuildCrop(Layout L, in CropMeta m, ReadOnlySpan<byte> feat, ReadOnlySpan<byte> packed,
                          Scratch sc, Span<short> dst)
    {
        dst.Clear();
        if (m.Std < ContrastFloor || m.Scale == 0) return false;
        if (L.N)
        {
            var q = MemoryMarshal.Cast<byte, sbyte>(feat);
            float s = m.Scale * NccUnit;
            for (int k = 0; k < D; k++) dst[L.OffN + k] = (short)Math.Round(q[k] * s);
        }
        if (L.E)
        {
            EdgeScore.Map(MemoryMarshal.Cast<byte, sbyte>(feat), m.Scale, m.Std, sc.E, sc.Tmp);
            for (int k = 0; k < D; k++) dst[L.OffE + k] = (short)Math.Round(sc.E[k] * EdgeScore.Unit);
        }
        var mbuf = sc.Mask;
        if (L.NeedMasks) Outline.Unpack(packed, mbuf);
        if (L.T)
            for (int k = 0; k < MD; k++) dst[L.OffT + k] = (short)(mbuf[k] != 0 ? 1 : -1);
        if (L.X)
        {
            Span<float> c = stackalloc float[Extras.Count];
            Extras.Crop(m, c);
            Extras.CropBlock(c, dst.Slice(L.OffX, Extras.Block));
        }
        return true;
    }

    static void WriteMatches(Weights w, FrameSet frames, int[] shaped, TopK global, float[] fScale,
                             float constant, CropMeta[] metas, int nCrops, string[] tiles)
    {
        var flatBest = FlatCandidates(metas, nCrops);
        var rowOf = new int[frames.Count];
        Array.Fill(rowOf, -1);
        for (int i = 0; i < shaped.Length; i++) rowOf[shaped[i]] = i;

        // Exact per-part scores for every kept match, to help tune the weights.
        using var featFs = new FileStream(Paths.Feats, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var maskFs = new FileStream(Paths.Masks, FileMode.Open, FileAccess.Read, FileShare.Read);
        var feat = new byte[D];
        var packed = new byte[Outline.MaskBytes];
        var scratch = new Scratch();
        var fe = new float[D];
        int edgeKept = 0, edgeOutside = 0;

        var path = Paths.Matches;
        var inv = CultureInfo.InvariantCulture;
        using (var o = new StreamWriter(path))
        {
            // percent = matching score (weighted average of ncc, edge, tone); rows are in
            // ranking order, which also counts the extra parts (rankscore).
            // shape stays empty here: only refine can measure it.
            o.WriteLine("frame,rank,percent,flat,tile,transform,x,y,w,h,method,ncc,edge,tone,shape," +
                        "contrast,rankscore");
            for (int f = 0; f < frames.Count; f++)
            {
                bool flat = rowOf[f] < 0;
                IEnumerable<(float pct, int id)> picks;
                if (flat)
                    picks = flatBest[Math.Clamp((int)Math.Round(frames.Mean[f]), 0, 255)]
                        .Select(p => (Math.Clamp(100f + p.score / 255f * 100f, 0f, 100f), p.id));
                else
                {
                    int r = rowOf[f];
                    picks = Enumerable.Range(0, K)
                        .Where(i => global.Id[r * K + i] >= 0)
                        .Select(i => (constant + global.Score[r * K + i] * fScale[r], global.Id[r * K + i]))
                        .OrderByDescending(p => p.Item1);
                }

                double ff = flat ? 0 : EdgeScore.FrameMap(frames, f, fe, scratch.Tmp);
                bool fHasEdges = ff >= EdgeScore.MinEnergy;
                int rank = 0;
                foreach (var (rankScore, id) in picks)
                {
                    var m = metas[id];
                    float pct = Math.Clamp(rankScore, 0f, 100f);
                    string ncc = "", edge = "", tone = "", extra = "", rs = "";
                    if (!flat && m.Std >= ContrastFloor)
                    {
                        featFs.Seek((long)id * D, SeekOrigin.Begin); featFs.ReadExactly(feat);
                        maskFs.Seek((long)id * Outline.MaskBytes, SeekOrigin.Begin); maskFs.ReadExactly(packed);
                        var ps = PartScores(frames, f, fHasEdges ? fe : null, ff, m, feat, packed, scratch, out double ratio);
                        if (fHasEdges) { edgeKept++; if (Math.Abs(ratio) > 1) edgeOutside++; }
                        ncc = ps[0].ToString("F1", inv);
                        if (!float.IsNaN(ps[1])) edge = ps[1].ToString("F1", inv);
                        tone = ps[2].ToString("F1", inv);
                        extra = string.Join(",", ps.Skip(Weights.CoreCount).Select(v => v.ToString("F1", inv)));
                        rs = rankScore.ToString("F2", inv);
                        // The matching score is the core parts only, so extras can't change its meaning.
                        float core = w.Ncc * ps[0] + w.Tone * ps[2] + (float.IsNaN(ps[1]) ? 0 : w.Edge * ps[1]);
                        pct = Math.Clamp(core / w.Sum, 0f, 100f);
                    }
                    o.WriteLine(string.Create(inv,
                        $"{f},{rank++},{pct:F2},{(flat ? 1 : 0)},{tiles[m.Tile]},{m.Transform},{m.X},{m.Y},{m.W},{m.Hgt},{w.Name},{ncc},{edge},{tone},,{extra},{rs}"));
                }
            }
        }
        if (edgeKept > 0 && edgeOutside * 20 > edgeKept)   // about 2% is normal; only mention it when it is common
            Console.WriteLine($"Note: {edgeOutside:N0} of {edgeKept:N0} kept matches have an edge ratio outside -1..1 " +
                              "(shown clamped to 0-100%, ranked unclamped).");
        Console.WriteLine($"Wrote {path}");
    }

    /// <summary>
    /// Exact part scores for frame f against one crop, in percent, in the order of
    /// Weights.AllNames: ncc, edge, tone, shape (always NaN here: refine measures it), contrast.
    /// edge is NaN when the frame has no edges (fe = null); fe and ff are the
    /// frame's edge map and its dot(fe, fe). ratio = the unclamped edge ratio.
    /// </summary>
    public static float[] PartScores(FrameSet frames, int f, float[]? fe, double ff, in CropMeta m,
                                     ReadOnlySpan<byte> feat, ReadOnlySpan<byte> packed, Scratch sc, out double ratio)
    {
        var r = new float[Weights.AllNames.Length];
        var q = MemoryMarshal.Cast<byte, sbyte>(feat);
        double dot = 0;
        for (int k = 0; k < D; k++) dot += frames.Q[f * D + k] * (double)q[k];
        r[0] = (float)Math.Clamp((dot * frames.Scale[f] * m.Scale + 1) * 50, 0, 100);

        ratio = double.NaN;
        r[1] = float.NaN;
        if (fe != null)
        {
            EdgeScore.Map(q, m.Scale, m.Std, sc.E, sc.Tmp);
            ratio = EdgeScore.Ratio(fe, ff, sc.E);
            r[1] = EdgeScore.Percent(ratio);
        }

        Outline.Unpack(packed, sc.Mask);
        var fMask = frames.Mask.AsSpan(f * MD, MD);
        r[2] = Outline.ToneAgreement(fMask, sc.Mask);
        r[Weights.ShapeIndex] = float.NaN;
        Span<float> c = stackalloc float[Extras.Count];
        Extras.Crop(m, c);
        Extras.Parts(c, r.AsSpan(Weights.CoreCount, Extras.Count));
        return r;
    }

    /// <summary>For each grey level 0-255: the K crops that best look like a plain field of that level.</summary>
    static (float score, int id)[][] FlatCandidates(CropMeta[] metas, int n)
    {
        var res = new (float, int)[256][];
        Parallel.For(0, 256, level =>
        {
            var t = new TopK(1);
            for (int i = 0; i < n; i++)
                t.Offer(0, -(Math.Abs(metas[i].Mean - level) + 0.5f * metas[i].Std), i);
            res[level] = Enumerable.Range(0, K).Select(j => (t.Score[j], t.Id[j]))
                .Where(p => p.Item2 >= 0).OrderByDescending(p => p.Item1).ToArray();
        });
        return res;
    }

    /// <summary>All frames against one block of crops. 2 frames x 4 crops of int32 accumulators.</summary>
    static unsafe void Kernel(short[] F, int nF2, short[] C, int c0, float[] cScale, int[] cId, TopK tk, int dim)
    {
        fixed (short* fBase = F, cBase = C)
        {
            for (int f = 0; f < nF2; f += 2)
            {
                short* f0 = fBase + (long)f * dim, f1 = f0 + dim;
                for (int c = c0; c < c0 + Block; c += 4)
                {
                    short* p0 = cBase + (long)c * dim, p1 = p0 + dim, p2 = p1 + dim, p3 = p2 + dim;
                    Vector256<int> a00 = default, a01 = default, a02 = default, a03 = default;
                    Vector256<int> a10 = default, a11 = default, a12 = default, a13 = default;
                    for (int k = 0; k < dim; k += 16)
                    {
                        var x0 = Avx.LoadVector256(f0 + k);
                        var x1 = Avx.LoadVector256(f1 + k);
                        var y0 = Avx.LoadVector256(p0 + k);
                        var y1 = Avx.LoadVector256(p1 + k);
                        var y2 = Avx.LoadVector256(p2 + k);
                        var y3 = Avx.LoadVector256(p3 + k);
                        a00 = Avx2.Add(a00, Avx2.MultiplyAddAdjacent(x0, y0));
                        a01 = Avx2.Add(a01, Avx2.MultiplyAddAdjacent(x0, y1));
                        a02 = Avx2.Add(a02, Avx2.MultiplyAddAdjacent(x0, y2));
                        a03 = Avx2.Add(a03, Avx2.MultiplyAddAdjacent(x0, y3));
                        a10 = Avx2.Add(a10, Avx2.MultiplyAddAdjacent(x1, y0));
                        a11 = Avx2.Add(a11, Avx2.MultiplyAddAdjacent(x1, y1));
                        a12 = Avx2.Add(a12, Avx2.MultiplyAddAdjacent(x1, y2));
                        a13 = Avx2.Add(a13, Avx2.MultiplyAddAdjacent(x1, y3));
                    }
                    float s0 = cScale[c], s1 = cScale[c + 1], s2 = cScale[c + 2], s3 = cScale[c + 3];
                    tk.Offer(f, Vector256.Sum(a00) * s0, cId[c]);
                    tk.Offer(f, Vector256.Sum(a01) * s1, cId[c + 1]);
                    tk.Offer(f, Vector256.Sum(a02) * s2, cId[c + 2]);
                    tk.Offer(f, Vector256.Sum(a03) * s3, cId[c + 3]);
                    tk.Offer(f + 1, Vector256.Sum(a10) * s0, cId[c]);
                    tk.Offer(f + 1, Vector256.Sum(a11) * s1, cId[c + 1]);
                    tk.Offer(f + 1, Vector256.Sum(a12) * s2, cId[c + 2]);
                    tk.Offer(f + 1, Vector256.Sum(a13) * s3, cId[c + 3]);
                }
            }
        }
    }
}
