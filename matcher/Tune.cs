using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Text;
using System.Text.Json;

/// <summary>
/// Weight tuning by picking favourites.
///
/// Setup (once per run, ~20-30 s): for a sample of frames, collect the top
/// candidates under many widely varied weight settings in one GPU pass, and
/// keep each candidate's part scores (ncc, fit, clutter, tone). Because the
/// combined score is a weighted sum of those parts, the winner for any new
/// weights can then be found from this pool instantly.
///
/// Rounds: 5 weight variations around the current estimate (the estimate
/// itself plus 4 random ones, spread narrowing as rounds go by). For each of
/// 20 frames, the distinct crops those variations pick are shown side by side
/// and you click the best. A pick means "this beat the others", which is fed
/// to the same pairwise learner as rate (Feedback.Fit); after each round the
/// estimate is refitted from all picks so far and saved for match --learned.
/// </summary>
static class Tune
{
    const int PoolFrames = 300;
    const int PoolSettings = 48;
    const int PoolVersion = 6;   // bump when the parts change, so an old saved pool isn't reused
    const int PoolPerSetting = 16;   // best candidates kept from each setting's search
    const int Variations = 5;
    const int RoundFrames = 20;
    const double Beta = 0.4;   // simulated picker only: sharpness of its preferences

    record Option(int Crop, double[] Parts, List<int> PickedBy);
    record Item(int Id, int Frame, List<Option> Options);

    public static void Run(int port, bool allowGpu, double[]? simulate = null, int simRounds = 0)
    {
        using var sc = new Feedback.Scorer();
        var frames = sc.Frames;

        // ---- sample frames with a shape ----
        var shaped = Enumerable.Range(0, frames.Count).Where(f => Matcher.IsShaped(frames, f, true)).ToList();
        var rnd = new Random(20261211);
        var sample = shaped.OrderBy(_ => rnd.Next()).Take(PoolFrames).OrderBy(f => f).ToArray();

        // ---- widely varied weight settings: core parts > 0, extras either sign ----
        var settings = new List<Weights> { new(2, 1, 0), new(1, 0, 0), new(1, 1, 1), new(1, 2, 0), new(1, 0.3f, 1) };
        float LogU() => (float)Math.Exp(Math.Log(0.05) + rnd.NextDouble() * (Math.Log(3) - Math.Log(0.05)));
        while (settings.Count < PoolSettings)
        {
            var core = new[] { LogU(), LogU(), rnd.NextDouble() < 0.4 ? 0 : LogU() };
            float cs = core.Sum();
            var ex = Enumerable.Range(0, Extras.Count)
                .Select(_ => rnd.NextDouble() < 0.4 ? 0f : (float)((rnd.NextDouble() * 2 - 1) * 0.6 * cs)).ToArray();
            settings.Add(new Weights(core[0], core[1], core[2], ex[0]));
        }

        var pool = LoadPool(sample, sc.Metas.Length);
        if (pool == null)
        {
        // ---- one search: every (sample frame, setting) is a row ----
        var L = new Matcher.Layout(new Weights(1, 1, 1, 1));
        int rows = sample.Length * settings.Count, dim = L.Dim;
        Console.WriteLine($"Building the candidate pool: {sample.Length} frames x {settings.Count} weight settings...");
        var X = new float[rows * dim];
        var x = new float[dim];
        for (int i = 0; i < sample.Length; i++)
            for (int j = 0; j < settings.Count; j++)
            {
                Matcher.FrameVector(settings[j], L, frames, sample[i], x);
                Array.Copy(x, 0, X, (i * settings.Count + j) * dim, dim);
            }
        var top = Matcher.Search(L, X, rows, allowGpu, out _);

        pool = new Dictionary<int, List<(int crop, double[] parts)>>();
        var idsOf = new HashSet<int>[sample.Length];
        for (int i = 0; i < sample.Length; i++)
        {
            var ids = new HashSet<int>();
            for (int j = 0; j < settings.Count; j++)
            {
                int r = i * settings.Count + j;
                foreach (var k in Enumerable.Range(0, Matcher.K).Where(k => top.Id[r * Matcher.K + k] >= 0)
                             .OrderByDescending(k => top.Score[r * Matcher.K + k]).Take(PoolPerSetting))
                    ids.Add(top.Id[r * Matcher.K + k]);
            }
            idsOf[i] = ids;
        }
        sc.PrepareShapes(Enumerable.Range(0, sample.Length).SelectMany(i => idsOf[i].Select(id => (sample[i], id))));
        for (int i = 0; i < sample.Length; i++)
        {
            var list = new List<(int, double[])>();
            foreach (var id in idsOf[i]) if (sc.Parts(sample[i], id) is { } p) list.Add((id, p));
            if (list.Count >= 2) pool[sample[i]] = list;
        }
        SavePool(pool, sample, sc.Metas.Length);
        }
        Console.WriteLine($"Pool: {pool.Values.Sum(l => l.Count):N0} candidates for {pool.Count} frames.");

        // ---- learner state ----
        var cur = Feedback.CurrentWeights();
        double total = cur.Take(Feedback.Core).Sum();   // core weights only: extras may be negative
        var prior = Feedback.Prior(cur);
        var votes = simulate == null ? Feedback.LoadVotes() : new List<Feedback.Vote>();
        var data = Feedback.VoteData(votes, sc);
        var theta = Feedback.Fit(data, prior);
        int round = 0, picksThisRound = 0, nextItem = 1, frameCursor = 0;
        var poolFrames = pool.Keys.OrderBy(_ => rnd.Next()).ToArray();
        var queue = new Queue<Item>();
        var pending = new Dictionary<int, Item>();
        double[] anchor = Feedback.ToWeights(theta, total);
        string lastRound = "";

        double Score(double[] w, double[] parts) { double s = 0; for (int k = 0; k < Feedback.NP; k++) s += w[k] * parts[k]; return s; }

        void StartRound()
        {
            round++;
            picksThisRound = 0;
            anchor = Feedback.ToWeights(theta, total);
            double sigma = Math.Max(0.2, 0.7 / Math.Sqrt(round));
            var vars = new List<double[]> { anchor };
            double floor = 0.03 * total;
            // Core weights vary by a random factor; extras by a random amount, so they
            // can leave 0 and change sign.
            while (vars.Count < Variations)
                vars.Add(anchor.Select((a, k) => k < Feedback.Core
                    ? Math.Max(a, floor) * Math.Exp(sigma * Gauss(rnd))
                    : a + sigma * 0.3 * total * Gauss(rnd)).ToArray());
            queue.Clear();
            int scanned = 0;
            while (queue.Count < RoundFrames && scanned < poolFrames.Length)
            {
                int f = poolFrames[frameCursor++ % poolFrames.Length]; scanned++;
                var c = pool[f];
                var opts = new Dictionary<int, Option>();
                for (int v = 0; v < vars.Count; v++)
                {
                    var best = c.MaxBy(o => Score(vars[v], o.parts));
                    if (!opts.TryGetValue(best.crop, out var o)) opts[best.crop] = o = new Option(best.crop, best.parts, new());
                    o.PickedBy.Add(v);
                }
                if (opts.Count < 2) continue;   // all variations agree: nothing to learn here
                queue.Enqueue(new Item(nextItem++, f, opts.Values.OrderBy(_ => rnd.Next()).ToList()));
            }
        }

        // Returns a line describing how the round ended.
        string Pick(Item item, int crop)
        {
            if (crop >= 0)
            {
                var win = item.Options.First(o => o.Crop == crop);
                foreach (var o in item.Options.Where(o => o.Crop != crop))
                {
                    if (simulate == null)
                    {
                        var v = new Feedback.Vote(item.Frame, sc.Ref(win.Crop), sc.Ref(o.Crop), "a", DateTime.Now.ToString("s"));
                        File.AppendAllText(Feedback.VotesPath, JsonSerializer.Serialize(v) + "\n");
                    }
                    data.Add((win.Parts.Zip(o.Parts, (a, b) => a - b).ToArray(), 1));
                }
            }
            picksThisRound++;
            if (picksThisRound < RoundFrames && queue.Count > 0) return "";
            FinishRound();
            StartRound();
            return lastRound;
        }

        // End of a round (or of tuning): refit from all picks so far, save, report movement.
        double[] FinishRound()
        {
            var before = anchor;
            theta = Feedback.Fit(data, prior);
            var after = Feedback.ToWeights(theta, total);
            double moved = 100 * before.Zip(after, (a, b) => Math.Abs(a - b)).Sum() / total;
            if (simulate == null) Feedback.SaveLearned(after, data.Count);
            lastRound = $"round {round} done ({picksThisRound} frames): weights {Feedback.WeightText(after)} (moved {moved:F0}%)";
            Console.WriteLine($"  {lastRound}");
            return after;
        }

        StartRound();

        if (simulate != null)
        {
            // Test mode: a simulated picker with known preferences answers the rounds.
            Console.WriteLine($"Simulating a picker who prefers: {Feedback.WeightText(simulate)}");
            for (int r = 0; r < simRounds; r++)
                for (int k = 0; k < RoundFrames && queue.Count > 0; k++)
                {
                    var item = queue.Dequeue();
                    var z = item.Options.Select(o => Math.Exp(Beta * Score(simulate, o.Parts) / simulate.Sum())).ToArray();
                    double u = rnd.NextDouble() * z.Sum(), acc = 0; int pick = 0;
                    for (; pick < z.Length - 1; pick++) { acc += z[pick]; if (u < acc) break; }
                    Pick(item, item.Options[pick].Crop);
                }
            return;
        }

        // ---- the web page ----
        using var images = new Feedback.Images(sc);
        var url = $"http://localhost:{port}/";
        using var listener = new HttpListener();
        listener.Prefixes.Add(url);
        listener.Start();
        Console.WriteLine($"Tuning page: {url}   (Ctrl+C to stop; picks are saved as you go, weights after every round)");
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; listener.Stop(); };
        if (Environment.GetEnvironmentVariable("NOOPEN") == null)
            try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); } catch { }

        bool ended = false, endedOnce = false;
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
                    if (queue.Count == 0) StartRound();
                    var item = queue.Dequeue();
                    pending[item.Id] = item;
                    body = JsonSerializer.SerializeToUtf8Bytes(new
                    {
                        item = item.Id, frame = item.Frame, crops = item.Options.Select(o => o.Crop).ToArray(),
                        round, n = picksThisRound + 1, of = RoundFrames,
                        weights = Feedback.WeightText(anchor), last = lastRound,
                    });
                }
                else if (path.StartsWith("/frame/")) { body = images.FrameJpg(int.Parse(path[7..^4])); type = "image/jpeg"; }
                else if (path.StartsWith("/crop/")) { body = images.CropJpg(int.Parse(path[6..^4])); type = "image/jpeg"; }
                else if (path == "/pick" && req.HttpMethod == "POST")
                {
                    using var r = new StreamReader(req.InputStream);
                    var v = JsonDocument.Parse(r.ReadToEnd()).RootElement;
                    string msg = "";
                    if (pending.Remove(v.GetProperty("item").GetInt32(), out var item))
                        msg = Pick(item, v.GetProperty("crop").GetInt32());
                    body = JsonSerializer.SerializeToUtf8Bytes(new { ok = true, roundDone = msg });
                }
                else if (path == "/end" && req.HttpMethod == "POST")
                {
                    // "End tuning": finish the current round with the picks made so far,
                    // save the weights, then stop the server once this answer is sent.
                    var w = FinishRound();
                    ended = true;
                    body = JsonSerializer.SerializeToUtf8Bytes(new
                    {
                        ok = true, round, picks = data.Count, weights = Feedback.WeightText(w),
                        file = Feedback.LearnedPath,
                    });
                }
                else { res.StatusCode = 404; body = Array.Empty<byte>(); }
                res.ContentType = type;
                res.Headers["Cache-Control"] = "no-store";
                res.ContentLength64 = body.Length;
                res.OutputStream.Write(body);
            }
            catch (Exception e) { Console.WriteLine($"  request failed: {e.Message}"); res.StatusCode = 500; }
            finally { try { res.Close(); } catch { } }
            // Stop a moment later, so the page receives the answer first.
            if (ended) { _ = Task.Delay(1500).ContinueWith(_ => { try { listener.Stop(); } catch { } }); ended = false; endedOnce = true; }
        }

        var final = Feedback.ToWeights(Feedback.Fit(data, prior), total);
        Feedback.SaveLearned(final, data.Count);
        Console.WriteLine(endedOnce
            ? $"Tuning ended from the page after round {round}. Weights: {Feedback.WeightText(final)}"
            : $"Stopped after {round - 1} full round(s). Weights: {Feedback.WeightText(final)}");
        Console.WriteLine($"Saved to {Feedback.LearnedPath}. Use them with:  dotnet run -c Release -- all full --learned");
    }

    static string PoolPath => Path.Combine(Paths.Data, "tune_pool.bin");

    /// <summary>The saved pool, if it was built for this index size and these sample frames.</summary>
    static Dictionary<int, List<(int crop, double[] parts)>>? LoadPool(int[] sample, int nCrops)
    {
        if (!File.Exists(PoolPath)) return null;
        try
        {
            using var r = new BinaryReader(File.OpenRead(PoolPath));
            if (r.ReadInt32() != PoolVersion || r.ReadInt32() != nCrops || r.ReadInt32() != PoolSettings) return null;
            int nf = r.ReadInt32();
            if (nf != sample.Length) return null;
            for (int i = 0; i < nf; i++) if (r.ReadInt32() != sample[i]) return null;
            var pool = new Dictionary<int, List<(int, double[])>>();
            int frames = r.ReadInt32();
            for (int i = 0; i < frames; i++)
            {
                int f = r.ReadInt32(), n = r.ReadInt32();
                var l = new List<(int, double[])>(n);
                for (int j = 0; j < n; j++)
                {
                    int id = r.ReadInt32();
                    var p = new double[Feedback.NP];
                    for (int k = 0; k < p.Length; k++) p[k] = r.ReadSingle();
                    l.Add((id, p));
                }
                pool[f] = l;
            }
            Console.WriteLine($"Using the saved candidate pool ({PoolPath}).");
            return pool;
        }
        catch { return null; }
    }

    static void SavePool(Dictionary<int, List<(int crop, double[] parts)>> pool, int[] sample, int nCrops)
    {
        using var w = new BinaryWriter(File.Create(PoolPath));
        w.Write(PoolVersion); w.Write(nCrops); w.Write(PoolSettings);
        w.Write(sample.Length); foreach (var f in sample) w.Write(f);
        w.Write(pool.Count);
        foreach (var (f, l) in pool)
        {
            w.Write(f); w.Write(l.Count);
            foreach (var (id, p) in l) { w.Write(id); foreach (var v in p) w.Write((float)v); }
        }
    }

    static double Gauss(Random r) => Math.Sqrt(-2 * Math.Log(1 - r.NextDouble())) * Math.Cos(2 * Math.PI * r.NextDouble());

    const string Page = """
<!doctype html><html><head><meta charset="utf-8"><title>Tune the weights</title>
<style>
 body{background:#1b1b1b;color:#ddd;font:15px system-ui,sans-serif;margin:0;padding:16px;text-align:center}
 h1{font-size:17px;font-weight:600;margin:2px 0} p.hint{color:#999;margin:2px 0 10px}
 #frame{width:min(34vw,480px);aspect-ratio:4/3;background:#000;border-radius:4px}
 .opts{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin-top:10px}
 .opt{width:min(19vw,300px);cursor:pointer} .opt img{width:100%;aspect-ratio:4/3;background:#000;border:3px solid transparent;border-radius:4px;display:block}
 .opt:hover img{border-color:#6c6} .opt div{color:#aaa;margin-top:3px}
 button{font:15px system-ui;background:#333;color:#eee;border:1px solid #555;border-radius:6px;padding:8px 16px;margin:10px 4px;cursor:pointer}
 button:hover{background:#444} #status{color:#999;font-size:13px} #last{color:#7c7;font-size:14px;min-height:18px;margin-top:6px}
 kbd{background:#333;border-radius:3px;padding:1px 5px}
</style></head><body>
<h1>Which crop matches the frame best?</h1>
<p class="hint">Click it, or press its number <kbd>1</kbd>–<kbd>5</kbd> · <kbd>0</kbd> none of them are good · <kbd>s</kbd> skip</p>
<img id="frame">
<div class="opts" id="opts"></div>
<button onclick="pick(-1)">None of them are good</button><button onclick="skip()">Skip</button>
<button id="end" onclick="endTuning()" style="background:#5a2a2a;border-color:#844">End tuning</button>
<div id="status"></div><div id="last"></div>
<script>
let cur=null,busy=false;
async function next(){busy=true;const r=await fetch('/next');cur=await r.json();
 document.getElementById('frame').src='/frame/'+cur.frame+'.jpg';
 const o=document.getElementById('opts');o.innerHTML='';
 cur.crops.forEach((c,i)=>{const d=document.createElement('div');d.className='opt';d.onclick=()=>pick(c);
  d.innerHTML='<img src="/crop/'+c+'.jpg"><div>'+(i+1)+'</div>';o.appendChild(d);});
 document.getElementById('status').textContent='round '+cur.round+' · frame '+cur.n+' of '+cur.of+' · current weights: '+cur.weights;
 if(cur.last)document.getElementById('last').textContent=cur.last;busy=false;}
async function pick(c){if(!cur||busy)return;busy=true;
 const r=await fetch('/pick',{method:'POST',body:JSON.stringify({item:cur.item,crop:c})});const j=await r.json();
 if(j.roundDone)document.getElementById('last').textContent=j.roundDone;next();}
async function skip(){if(!cur||busy)return;busy=true;
 await fetch('/pick',{method:'POST',body:JSON.stringify({item:cur.item,crop:-1})});next();}
async function endTuning(){if(busy)return;
 if(!confirm('End tuning? This round is finished with the picks made so far and the weights are saved.'))return;
 busy=true;cur=null;let j=null;
 try{const r=await fetch('/end',{method:'POST'});j=await r.json();}catch(e){}
 const w=j?'<p class="hint">Round '+j.round+' finished; fitted from '+j.picks+' comparisons.</p>'+
   '<p style="font-size:18px;margin:18px">'+j.weights+'</p><p class="hint">Saved to '+j.file+'</p>'
  :'<p class="hint">The weights were saved; the terminal shows them.</p>';
 document.body.innerHTML='<h1>Tuning finished</h1>'+w+
  '<p class="hint">Use them with: <kbd>dotnet run -c Release -- all full --learned</kbd></p><p class="hint">You can close this page.</p>';}
document.addEventListener('keydown',e=>{if(!cur)return;const k=parseInt(e.key);
 if(k>=1&&k<=cur.crops.length)pick(cur.crops[k-1]);else if(e.key==='0')pick(-1);else if(e.key==='s')skip();});
next();
</script></body></html>
""";
}
