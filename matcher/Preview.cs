using System.Globalization;
using OpenCvSharp;

/// <summary>Contact sheet and a short side-by-side clip from matches.csv (best match per frame).</summary>
static partial class Preview
{
    /// <summary>Parts: the score parts in Weights.AllNames order, in percent (NaN = not in the file).</summary>
    /// <summary>R: the refined crop (Refine), or null for the indexed rectangle.</summary>
    record Match(int Frame, float Score, bool Flat, string Tile, int T, int X, int Y, int W, int H, string Method, float[] Parts,
                 Refine.Pose? R = null)
    {
        /// <summary>Centre of the shown crop in the transformed tile.</summary>
        public (double x, double y) Centre => R != null ? (R.Cx, R.Cy) : (X + W / 2.0, Y + H / 2.0);
    }

    /// <summary>The crop as shown, resized to size: the refined version when there is one.</summary>
    static Mat CutShown(Mat tile, Match m, Size size)
    {
        if (m.R != null) return Refine.Cut(tile, m.R, size);
        using var roi = new Mat(tile, new Rect(m.X, m.Y, m.W, m.H));
        var dst = new Mat();
        Cv2.Resize(roi, dst, size, 0, 0, InterpolationFlags.Cubic);
        return dst;
    }

    static Dictionary<int, Match> LoadBest() =>
        ReadMatches(onlyTop: true).ToDictionary(r => r.M.Frame, r => r.M);

    /// <summary>
    /// Every row of matches.csv (or only rank 0) with its rank and ranking score:
    /// the rankscore column for shaped frames, the matching score for all-black/white
    /// frames (they have no rankscore).
    /// </summary>
    static IEnumerable<(Match M, int Rank, double S)> ReadMatches(bool onlyTop)
    {
        // Part columns are found by name, in Weights.AllNames order (-1 = not in this file,
        // e.g. edge in a file from before the edge part).
        var header = File.ReadLines(Paths.Matches).First().Split(',');
        var partColumns = Weights.AllNames.Select(n => Array.IndexOf(header, n)).ToArray();
        int cAng = Array.IndexOf(header, "angle"), cCx = Array.IndexOf(header, "cx"), cCy = Array.IndexOf(header, "cy"), cCw = Array.IndexOf(header, "cw");
        int cRank = Array.IndexOf(header, "rankscore");
        foreach (var line in File.ReadLines(Paths.Matches).Skip(1))
        {
            var p = line.Split(',');
            if (onlyTop && p[1] != "0") continue;
            var inv = CultureInfo.InvariantCulture;
            if (p.Length < 11) throw new Exception("matches.csv is from an older version; run match again.");
            var parts = partColumns.Select(c => c >= 0 && c < p.Length && float.TryParse(p[c], NumberStyles.Float, inv, out float v) ? v : float.NaN).ToArray();
            Refine.Pose? pose = null;
            if (cAng >= 0 && cCw < p.Length && p[3] == "0"
                && double.TryParse(p[cAng], NumberStyles.Float, inv, out double ang) && double.TryParse(p[cCx], NumberStyles.Float, inv, out double cx)
                && double.TryParse(p[cCy], NumberStyles.Float, inv, out double cy) && double.TryParse(p[cCw], NumberStyles.Float, inv, out double cw))
                pose = new Refine.Pose(cx, cy, cw, ang * Math.PI / 180);
            var m = new Match(int.Parse(p[0]), float.Parse(p[2], inv), p[3] == "1",
                p[4], int.Parse(p[5]), int.Parse(p[6]), int.Parse(p[7]), int.Parse(p[8]), int.Parse(p[9]), p[10], parts, pose);
            double s = cRank >= 0 && cRank < p.Length && double.TryParse(p[cRank], NumberStyles.Float, inv, out double rs) ? rs : m.Score;
            yield return (m, int.Parse(p[1]), s);
        }
    }

    /// <summary>
    /// Two matches count as the same image when they come from the same tile in the
    /// same orientation and the crop moved at most 30% of its width (the rule
    /// smoothing uses for one continuous run).
    /// </summary>
    static bool SameImage(Match a, Match b)
    {
        if (a.Tile != b.Tile || a.T != b.T) return false;
        var (ax, ay) = a.Centre; var (bx, by) = b.Centre;
        double aw = a.R?.W ?? a.W, bw = b.R?.W ?? b.W;
        return Math.Sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by)) <= 0.3 * Math.Max(aw, bw);
    }

    /// <summary>
    /// --sequence COST: picks one of each frame's candidates for the whole video at
    /// once (Viterbi / dynamic programming), maximising the total ranking score minus
    /// COST for every change to a different image. Every frame still shows a crop
    /// matched to that frame; staying on an image just means taking that image's
    /// crop for this frame when it is close enough to the frame's best.
    /// </summary>
    static Dictionary<int, Match> SequencePick(double cost)
    {
        var cand = ReadMatches(onlyTop: false).GroupBy(r => r.M.Frame).OrderBy(g => g.Key)
            .Select(g => g.OrderBy(r => r.Rank).ToArray()).ToArray();
        int n = cand.Length;
        var back = new int[n][];
        var prev = cand[0].Select(c => c.S).ToArray();
        for (int t = 1; t < n; t++)
        {
            var a = cand[t - 1]; var b = cand[t];
            bool next = b[0].M.Frame == a[0].M.Frame + 1;
            var cur = new double[b.Length]; back[t] = new int[b.Length];
            for (int j = 0; j < b.Length; j++)
            {
                double best = double.NegativeInfinity; int arg = 0;
                for (int i = 0; i < a.Length; i++)
                {
                    double v = prev[i] - (next && SameImage(a[i].M, b[j].M) ? 0 : cost);
                    if (v > best) { best = v; arg = i; }
                }
                cur[j] = best + b[j].S; back[t][j] = arg;
            }
            prev = cur;
        }
        var path = new int[n];
        int k = 0;
        for (int i = 1; i < prev.Length; i++) if (prev[i] > prev[k]) k = i;
        for (int t = n - 1; t >= 0; t--) { path[t] = k; if (t > 0) k = back[t][k]; }

        var res = new Dictionary<int, Match>();
        int changes = 0, moved = 0; double loss = 0; int shaped = 0;
        for (int t = 0; t < n; t++)
        {
            var m = cand[t][path[t]].M;
            res[m.Frame] = m;
            if (path[t] != 0) moved++;
            if (!cand[t][0].M.Flat) { shaped++; loss += cand[t][0].M.Score - m.Score; }
            if (t > 0 && !SameImage(cand[t - 1][path[t - 1]].M, m)) changes++;
        }
        using var cap = new VideoCapture(Paths.Video);
        double secs = n / Math.Max(cap.Fps, 1);
        Console.WriteLine($"Sequence (cost {cost:0.##}): {changes / secs:F1} image changes per second, " +
                          $"{100.0 * moved / n:F0}% of frames not on their own top match, " +
                          $"average score given up {loss / Math.Max(shaped, 1):F2} points.");
        return res;
    }

    /// <summary>Matching score as a percentage; the matcher writes it for every method.</summary>
    static float Percent(Match m) => m.Score;

    /// <summary>How matches are held over groups of frames: --lowframe N or --d-lowframe N.</summary>
    public record Grouping(int N = 1, bool Dynamic = false, float? Threshold = null, double Sequence = 0)
    {
        public string Suffix => N <= 1 ? "" : Dynamic ? $"_dlow{N}" : $"_low{N}";
    }

    /// <summary>
    /// The match to show for each frame. With lowframe = N, frames are grouped
    /// in blocks of N (0..N-1, N..2N-1, ...); every frame in a block shows the
    /// match of whichever frame in the block scored highest. All-black/white
    /// frames are scored on a different scale (brightness), so they only win
    /// a block when every frame in it is flat.
    /// Dynamic (--d-lowframe N): only blocks where some shaped frame scores below
    /// the threshold are held like that; the others show each frame's own match.
    /// </summary>
    static Dictionary<int, Match> Shown(Dictionary<int, Match> best, Grouping g)
    {
        if (g.N <= 1) return best;
        float threshold = g.Dynamic ? g.Threshold ?? DefaultThreshold(best) : 0;
        var res = new Dictionary<int, Match>();
        int groups = 0, held = 0;
        foreach (var group in best.Values.GroupBy(m => m.Frame / g.N))
        {
            groups++;
            var shaped = group.Where(m => !m.Flat).ToList();
            // Dynamic: a group keeps its own per-frame matches unless one of its
            // shaped frames scores below the threshold.
            if (g.Dynamic && shaped.All(m => Percent(m) >= threshold))
            {
                foreach (var m in group) res[m.Frame] = m;
                continue;
            }
            held++;
            var pool = shaped.Count > 0 ? shaped : group.ToList();
            var top = pool.MaxBy(Percent)!;
            foreach (var m in group) res[m.Frame] = top;
        }
        if (g.Dynamic)
            Console.WriteLine($"Dynamic lowframe: threshold {threshold:F1}%, {held} of {groups} groups of {g.N} " +
                              $"held their best match ({100.0 * held / Math.Max(groups, 1):F0}%).");
        return res;
    }

    /// <summary>
    /// Smooths the refined crops' position, size and angle over runs of
    /// consecutive frames that show the same image (Gaussian, sigma in frames),
    /// so the picture glides instead of wobbling. A jump of more than 30% of the
    /// crop width starts a new run, so two different places in one image are not
    /// blended. sigma 0 = off.
    /// </summary>
    static Dictionary<int, Match> Smooth(Dictionary<int, Match> shown, double sigma)
    {
        if (sigma <= 0) return shown;
        var res = new Dictionary<int, Match>(shown);
        var frames = shown.Keys.OrderBy(f => f).ToList();
        var jumpsBefore = new List<double>(); var jumpsAfter = new List<double>();
        int runs = 0;
        bool Joins(Match a, Match b, int fa, int fb) =>
            fb == fa + 1 && a.R != null && b.R != null && !a.Flat && !b.Flat && a.Tile == b.Tile && a.T == b.T
            && Math.Sqrt(Math.Pow(a.R.Cx - b.R.Cx, 2) + Math.Pow(a.R.Cy - b.R.Cy, 2)) <= 0.3 * a.R.W;
        for (int i = 0; i < frames.Count;)
        {
            int j = i + 1;
            while (j < frames.Count && Joins(shown[frames[j - 1]], shown[frames[j]], frames[j - 1], frames[j])) j++;
            if (j - i >= 2)
            {
                runs++;
                var poses = frames.GetRange(i, j - i).Select(f => shown[f].R!).ToList();
                // Unwrap angles so averaging never crosses +-180 degrees.
                var ang = new double[poses.Count];
                ang[0] = poses[0].Angle;
                for (int k = 1; k < poses.Count; k++)
                    ang[k] = ang[k - 1] + Math.Atan2(Math.Sin(poses[k].Angle - ang[k - 1]), Math.Cos(poses[k].Angle - ang[k - 1]));
                int r = (int)Math.Ceiling(3 * sigma);
                Refine.Pose? prev = null;
                for (int k = 0; k < poses.Count; k++)
                {
                    double sw = 0, cx = 0, cy = 0, w = 0, a = 0;
                    for (int d = Math.Max(0, k - r); d <= Math.Min(poses.Count - 1, k + r); d++)
                    {
                        double g = Math.Exp(-(d - k) * (d - k) / (2 * sigma * sigma));
                        sw += g; cx += g * poses[d].Cx; cy += g * poses[d].Cy; w += g * poses[d].W; a += g * ang[d];
                    }
                    var p = new Refine.Pose(cx / sw, cy / sw, w / sw, a / sw);
                    int f = frames[i + k];
                    res[f] = shown[f] with { R = p };
                    if (k > 0)
                    {
                        jumpsBefore.Add(Math.Sqrt(Math.Pow(poses[k].Cx - poses[k - 1].Cx, 2) + Math.Pow(poses[k].Cy - poses[k - 1].Cy, 2)) / poses[k].W);
                        jumpsAfter.Add(Math.Sqrt(Math.Pow(p.Cx - prev!.Cx, 2) + Math.Pow(p.Cy - prev.Cy, 2)) / p.W);
                    }
                    prev = p;
                }
            }
            i = j;
        }
        static double P90(List<double> l) { var s = l.OrderBy(v => v).ToList(); return s.Count == 0 ? 0 : s[(int)(s.Count * 0.9)]; }
        static double Mean(List<double> l) => l.Count == 0 ? 0 : l.Average();
        if (runs > 0)
            Console.WriteLine($"Smoothing: {runs} runs of frames on the same image; movement between frames " +
                              $"{Mean(jumpsBefore):P1} -> {Mean(jumpsAfter):P1} of the crop width on average " +
                              $"(90%: {P90(jumpsBefore):P1} -> {P90(jumpsAfter):P1}).");
        return res;
    }

    /// <summary>Default dynamic threshold: the score of the weakest 25% of shaped frames.</summary>
    static float DefaultThreshold(Dictionary<int, Match> best)
    {
        var scores = best.Values.Where(m => !m.Flat).Select(Percent).OrderBy(p => p).ToList();
        return scores.Count == 0 ? 0 : scores[scores.Count / 4];
    }

    // Tiles already rotated/mirrored, keyed "tile|transform". Filled in parallel
    // at the start of each render batch, read concurrently while composing.
    static readonly System.Collections.Concurrent.ConcurrentDictionary<string, Mat> cache = new();
    const int CacheMax = 96;

    static string Key(Match m) => $"{m.Tile}|{m.T}";

    /// <summary>Makes sure every tile in matches is loaded, evicting unneeded ones first.</summary>
    static void Prefetch(IEnumerable<Match> matches)
    {
        var need = matches.GroupBy(Key).ToDictionary(g => g.Key, g => g.First());
        if (cache.Count + need.Count > CacheMax)
            foreach (var k in cache.Keys.Where(k => !need.ContainsKey(k)).ToList())
                if (cache.TryRemove(k, out var old)) old.Dispose();
        var missing = need.Where(kv => !cache.ContainsKey(kv.Key)).Select(kv => kv.Value).ToList();
        Parallel.ForEach(missing, m =>
        {
            using var img = Cv2.ImRead(Path.Combine(Paths.Root, m.Tile), ImreadModes.Color);
            cache[Key(m)] = Features.Transform(img, m.T);
        });
    }

    static Mat Crop(Match m, Size size)
    {
        if (!cache.TryGetValue(Key(m), out var t)) { Prefetch(new[] { m }); t = cache[Key(m)]; }
        return CutShown(t, m, size);
    }

    /// <summary>
    /// Frames next to their best match. Default: 12 frames evenly spaced through
    /// the video (so different weight settings show the same frames). flat: the
    /// all-black/white frames. bestOnly: the highest-scoring frames with shapes,
    /// at least 2 seconds apart and from different images (the hall of fame).
    /// </summary>
    public static void ContactSheet(bool flat = false, int count = 12, bool bestOnly = false)
    {
        var best = LoadBest();
        using var cap = new VideoCapture(Paths.Video);
        var shaped = best.Values.Where(m => m.Flat == flat).OrderBy(m => m.Frame).ToList();
        int total = best.Keys.Max() + 1;
        List<Match> picks;
        if (bestOnly)
        {
            picks = new();
            int gap = (int)Math.Round(2 * cap.Fps);
            foreach (var m in shaped.OrderByDescending(Percent))
            {
                if (picks.Any(p => Math.Abs(p.Frame - m.Frame) < gap || p.Tile == m.Tile)) continue;
                picks.Add(m);
                if (picks.Count == count) break;
            }
        }
        else
            picks = Enumerable.Range(0, count)
                .Select(i => shaped.FirstOrDefault(m => m.Frame >= (int)((i + 0.5) * total / count)) ?? shaped[^1])
                .ToList();
        string method = shaped.Count > 0 ? shaped[0].Method : "match";

        var cell = bestOnly ? new Size(320, 240) : new Size(240, 180);
        int cols = 3, rows = (count + cols - 1) / cols;
        using var sheet = new Mat(rows * (cell.Height + 24), cols * (cell.Width * 2 + 12), MatType.CV_8UC3, Scalar.All(40));
        using var frame = new Mat();
        for (int i = 0; i < picks.Count; i++)
        {
            var m = picks[i];
            cap.Set(VideoCaptureProperties.PosFrames, m.Frame);
            cap.Read(frame);
            using var small = frame.Resize(cell, 0, 0, InterpolationFlags.Area);
            using var crop = Crop(m, cell);
            int x0 = (i % cols) * (cell.Width * 2 + 12), y0 = (i / cols) * (cell.Height + 24);
            small.CopyTo(new Mat(sheet, new Rect(x0, y0, cell.Width, cell.Height)));
            crop.CopyTo(new Mat(sheet, new Rect(x0 + cell.Width, y0, cell.Width, cell.Height)));
            Cv2.PutText(sheet, $"frame {m.Frame}  matching score {Percent(m):F1}%", new Point(x0 + 4, y0 + cell.Height + 17),
                HersheyFonts.HersheySimplex, 0.45, Scalar.All(230), 1, LineTypes.AntiAlias);
        }
        var path = Path.Combine(Paths.Results, bestOnly ? "best_matches.png" : flat ? "contact_sheet_flat.png" : "contact_sheet.png");
        Cv2.ImWrite(path, sheet);
        Console.WriteLine($"Wrote {path}");
    }

    /// <summary>
    /// Side-by-side video of frames [from, to), with the matching score under it.
    /// to = null means to the end of the video. lowframe > 1 holds the best
    /// match of each group of that many frames (see Shown).
    /// </summary>
    static Dashboard? dashboard;   // null = the plain side-by-side layout (--simple)

    public static void Clip(int from, int? to, Grouping g, bool simple = false, double smooth = 2)
    {
        var shown = Smooth(g.Sequence > 0 ? SequencePick(g.Sequence) : Shown(LoadBest(), g), smooth);
        using var cap = new VideoCapture(Paths.Video);
        dashboard = simple ? null : new Dashboard(shown, cap.Fps, cap.FrameCount);
        var size = new Size(480, 360);
        int end = Math.Min(to ?? int.MaxValue, cap.FrameCount);
        var name = from == 0 && to == null ? "video.mp4" : $"clip_{from}-{end}.mp4";
        var path = Path.Combine(Paths.Results, name);
        var silent = Path.Combine(Paths.Data, Path.GetFileNameWithoutExtension(name) + ".silent.mp4");
        Console.WriteLine($"Rendering frames {from}-{end} to {name}" +
                          (g.N > 1 ? $" ({(g.Dynamic ? "weak groups hold" : "best of")} every {g.N} frames)" : "") + "...");
        var ffmpeg = FindFfmpeg();
        if (ffmpeg != null)
        {
            // Frames go straight into ffmpeg (no intermediate file), which adds the
            // audio and encodes H.264 on the GPU's NVENC encoder when it can.
            bool nvenc = NvencWorks(ffmpeg);
            if (RenderPiped(ffmpeg, nvenc, shown, cap, size, from, end, path))
            {
                Console.WriteLine($"Wrote {path} (with sound, {(nvenc ? "GPU NVENC" : "CPU x264")} encoding)");
                return;
            }
            Console.WriteLine("Direct ffmpeg render failed; falling back to the slower two-step render.");
        }

        RenderSilent(shown, cap, size, from, end, silent);
        if (ffmpeg == null)
        {
            File.Move(silent, path, overwrite: true);
            Console.WriteLine($"Wrote {path} (no sound: ffmpeg not found; install it with  winget install Gyan.FFmpeg)");
            return;
        }
        if (AddAudio(ffmpeg, silent, Paths.Video, from / cap.Fps, path))
        {
            File.Delete(silent);
            Console.WriteLine($"Wrote {path} (with sound)");
        }
        else
        {
            File.Move(silent, path, overwrite: true);
            Console.WriteLine($"Wrote {path} (no sound: ffmpeg failed, see above)");
        }
    }

    static bool? nvencWorks;

    /// <summary>Whether this ffmpeg can encode with NVIDIA's hardware encoder (tested once).</summary>
    static bool NvencWorks(string ffmpeg)
    {
        if (nvencWorks is bool known) return known;
        var psi = new System.Diagnostics.ProcessStartInfo(ffmpeg) { RedirectStandardError = true, UseShellExecute = false };
        foreach (var a in new[] { "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.2",
                                  "-c:v", "h264_nvenc", "-f", "null", "-" })
            psi.ArgumentList.Add(a);
        try
        {
            using var p = System.Diagnostics.Process.Start(psi)!;
            p.StandardError.ReadToEnd();
            p.WaitForExit();
            nvencWorks = p.ExitCode == 0;
        }
        catch { nvencWorks = false; }
        if (nvencWorks == false) Console.WriteLine("NVENC not available in this ffmpeg; encoding on the CPU.");
        return nvencWorks.Value;
    }

    /// <summary>Renders frames and writes them as raw pixels into ffmpeg, which muxes in the audio.</summary>
    static bool RenderPiped(string ffmpeg, bool nvenc, Dictionary<int, Match> shown, VideoCapture cap, Size size,
                            int from, int end, string path)
    {
        var outSize = OutSize(size);
        var inv = CultureInfo.InvariantCulture;
        var psi = new System.Diagnostics.ProcessStartInfo(ffmpeg)
        {
            RedirectStandardInput = true, RedirectStandardError = true, UseShellExecute = false,
        };
        var args = new List<string>
        {
            "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", $"{outSize.Width}x{outSize.Height}",
            "-r", cap.Fps.ToString("0.###", inv), "-i", "-",
            "-ss", (from / cap.Fps).ToString("F3", inv), "-i", Paths.Video,
            "-map", "0:v:0", "-map", "1:a:0?",
        };
        args.AddRange(nvenc
            ? new[] { "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0" }
            : new[] { "-c:v", "libx264", "-crf", "18", "-preset", "medium" });
        args.AddRange(new[] { "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", path });
        foreach (var a in args) psi.ArgumentList.Add(a);

        using var p = System.Diagnostics.Process.Start(psi)!;
        var err = new System.Text.StringBuilder();
        p.ErrorDataReceived += (_, e) => { if (e.Data != null) lock (err) err.AppendLine(e.Data); };
        p.BeginErrorReadLine();
        var stdin = p.StandardInput.BaseStream;
        var buf = new byte[outSize.Width * outSize.Height * 3];
        try
        {
            ComposeFrames(shown, cap, size, from, end, frame =>
            {
                System.Runtime.InteropServices.Marshal.Copy(frame.Data, buf, 0, buf.Length);
                stdin.Write(buf, 0, buf.Length);
            });
            stdin.Close();
        }
        catch (IOException) { /* ffmpeg exited early; reported below */ }
        p.WaitForExit();
        if (p.ExitCode != 0) Console.WriteLine($"ffmpeg error:\n{err}");
        return p.ExitCode == 0;
    }

    /// <summary>
    /// Re-encodes the rendered picture to H.264 and takes the audio for the same
    /// time span from the source video. A source without audio still works.
    /// </summary>
    static bool AddAudio(string ffmpeg, string silentVideo, string source, double startSec, string output)
    {
        var psi = new System.Diagnostics.ProcessStartInfo(ffmpeg)
        {
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        foreach (var a in new[]
        {
            "-y", "-hide_banner", "-loglevel", "error",
            "-i", silentVideo,
            "-ss", startSec.ToString("F3", CultureInfo.InvariantCulture), "-i", source,
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", output,
        }) psi.ArgumentList.Add(a);

        using var p = System.Diagnostics.Process.Start(psi)!;
        var err = p.StandardError.ReadToEnd();
        p.WaitForExit();
        if (p.ExitCode != 0) Console.WriteLine($"ffmpeg error:\n{err}");
        return p.ExitCode == 0;
    }

    /// <summary>ffmpeg on PATH, or where winget puts it (a shell opened before the install won't see the new PATH).</summary>
    static string? FindFfmpeg()
    {
        var path = Environment.GetEnvironmentVariable("PATH") ?? "";
        foreach (var dir in path.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            var f = Path.Combine(dir.Trim('"'), "ffmpeg.exe");
            if (File.Exists(f)) return f;
        }
        var local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        var link = Path.Combine(local, "Microsoft", "WinGet", "Links", "ffmpeg.exe");
        if (File.Exists(link)) return link;
        var pkgs = Path.Combine(local, "Microsoft", "WinGet", "Packages");
        if (Directory.Exists(pkgs))
            foreach (var d in Directory.GetDirectories(pkgs, "*FFmpeg*"))
            {
                var hit = Directory.GetFiles(d, "ffmpeg.exe", SearchOption.AllDirectories).FirstOrDefault();
                if (hit != null) return hit;
            }
        return null;
    }

    const int CaptionHeight = 40;  // strip under the video with the matching score

    static Size OutSize(Size size) => dashboard != null ? Dashboard.Size : new(size.Width * 2, size.Height + CaptionHeight);

    static void RenderSilent(Dictionary<int, Match> shown, VideoCapture cap, Size size, int from, int end, string path)
    {
        using var vw = new VideoWriter(path, FourCC.MP4V, cap.Fps, OutSize(size));
        if (!vw.IsOpened()) throw new Exception("Can't open the video writer.");
        ComposeFrames(shown, cap, size, from, end, m => vw.Write(m));
    }

    /// <summary>
    /// Builds each side-by-side frame with its caption and hands it to write, in
    /// order. Frames are read in batches; the tiles a batch needs are decoded in
    /// parallel, the batch's frames are composed on all cores, then written. The
    /// next batch is read from the video while the current one is composed.
    /// </summary>
    static void ComposeFrames(Dictionary<int, Match> shown, VideoCapture cap, Size size, int from, int end, Action<Mat> write)
    {
        int Batch = dashboard != null ? 48 : 120;   // dashboard frames are 6 MB each
        var outSize = OutSize(size);
        cap.Set(VideoCaptureProperties.PosFrames, from);
        var outs = new Mat[Batch];
        for (int i = 0; i < Batch; i++) outs[i] = new Mat(outSize, MatType.CV_8UC3);

        List<Mat> ReadBatch(int start)
        {
            var list = new List<Mat>();
            for (int f = start; f < Math.Min(start + Batch, end); f++)
            {
                var m = new Mat();
                if (!cap.Read(m)) { m.Dispose(); break; }
                list.Add(m);
            }
            return list;
        }

        int next = 0, reported = 0;
        var batch = ReadBatch(from);
        try
        {
            for (int start = from; batch.Count > 0; start += Batch)
            {
                int n = batch.Count;
                var cur = batch;
                var reading = start + n < end ? Task.Run(() => ReadBatch(start + n)) : Task.FromResult(new List<Mat>());

                Prefetch(Enumerable.Range(start, n).Where(shown.ContainsKey).Select(f => shown[f]));
                Parallel.For(0, n, i =>
                {
                    if (dashboard != null) dashboard.Compose(start + i, cur[i], outs[i]);
                    else ComposeOne(shown, size, start + i, cur[i], outs[i]);
                });
                for (int i = 0; i < n; i++) write(outs[i]);
                foreach (var m in cur) m.Dispose();

                next = start + n - from;
                if (next / 1000 > reported) { reported = next / 1000; Console.WriteLine($"  {next}/{end - from} frames"); }
                batch = reading.Result;
            }
        }
        finally
        {
            foreach (var o in outs) o.Dispose();
            foreach (var m in batch) m.Dispose();
        }
    }

    static void ComposeOne(Dictionary<int, Match> shown, Size size, int f, Mat frame, Mat outFrame)
    {
        var caption = new Rect(0, size.Height, outFrame.Width, CaptionHeight);
        using (var left = new Mat(outFrame, new Rect(0, 0, size.Width, size.Height)))
            Cv2.Resize(frame, left, size, 0, 0, InterpolationFlags.Area);
        using (var cap = new Mat(outFrame, caption)) cap.SetTo(Scalar.All(25));

        string text = "no match";
        if (shown.TryGetValue(f, out var m))
        {
            using var crop = Crop(m, size);
            using var right = new Mat(outFrame, new Rect(size.Width, 0, size.Width, size.Height));
            crop.CopyTo(right);
            text = $"matching score {Percent(m):F1}%" + (m.Frame != f ? $"  (frame {m.Frame})" : "");
        }
        Cv2.PutText(outFrame, $"frame {f}", new Point(12, size.Height + 27),
            HersheyFonts.HersheySimplex, 0.7, Scalar.All(200), 1, LineTypes.AntiAlias);
        Cv2.PutText(outFrame, text, new Point(size.Width + 12, size.Height + 27),
            HersheyFonts.HersheySimplex, 0.6, Scalar.All(240), 2, LineTypes.AntiAlias);
    }
}
