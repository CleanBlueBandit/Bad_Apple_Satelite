using System.Diagnostics;
using System.Globalization;
using OpenCvSharp;

/// <summary>
/// Refines matches by moving, zooming and rotating each candidate crop so its
/// main shape lines up with the frame's main shape (shape alignment by moments),
/// then polishing with small steps. Every version is scored the same way as the
/// index (96x72 grey -> Features / mask / edge map) and kept only if its ranking
/// score beats the unchanged crop scored the same way.
///
///   frame main shape: the largest blob of the non-background tone (background =
///     the tone with more border pixels), after removing thin parts
///   satellite shape:  blobs of the same tone in a region 1.6x around the crop,
///     split at the crop's own Otsu level; the three largest are tried
///   alignment:        centres on each other, areas equal, long axes parallel
///     (both directions); round shapes keep their angle
///   limits:           the crop stays inside the image, at least MinSourceW
///     source pixels wide, and with at most 1% empty swath edge
///
/// The refined crop is written as extra columns (angle, cx, cy, cw) next to the
/// unchanged index crop, so rating/learning still find the indexed crop.
///
/// Refine also measures the shape part (ShapeIoU): at 96x72, how well the crop's
/// dark/light areas cover the frame's main shape (intersection over union, near
/// the shape only). It counts in the ranking, so alignment and polish aim for it.
/// </summary>
static class Refine
{
    /// <summary>Smallest crop width in source pixels (keeps pixels from showing in the 640 px panel).</summary>
    public const double MinSourceW = 160;
    const int SW = 96, SH = 72;            // scoring size: same as the indexer's crops
    const int RW = 48;                     // shape finding: the crop's width maps to 48 px
    const double RegionScale = 1.6;
    const double MinShapeArea = 0.015;     // share of the crop area
    const double RoundRatio = 1.4;         // long/short axis below this = round, angle unreliable
    const double MaxNodata = 0.01;
    const int NodataLevel = 8;
    const int D = Features.D, MD = Outline.MD;

    /// <summary>A crop in the transformed tile: centre, width (full-resolution pixels), angle (radians).</summary>
    public record Pose(double Cx, double Cy, double W, double Angle)
    {
        public double H => W * 0.75;
    }

    record struct Shape(double Cx, double Cy, double Area, double Theta, double Ratio);

    sealed class FrameInfo
    {
        public float[]? Fe; public double Ff;
        public Shape? Main;          // in frame mask pixels (48x36)
        public bool MainLight;
        public HiShape? Hi;          // the main shape at 96x72, for the shape part
    }

    /// <summary>
    /// A frame's main shape at 96x72 (1 = shape), the region around it the shape
    /// part looks at, and whether the shape is the light tone.
    /// </summary>
    public sealed record HiShape(byte[] Mask, Rect Region, bool Light);

    /// <summary>Shape part when it can't be measured (no main shape, crop not scorable): neutral, for ranking only.</summary>
    public const float ShapeNeutral = 50;
    const double RegionPad = 0.25;         // the shape part's region: the shape's box plus 25% of its size each side

    /// <summary>The frame's main shape at 96x72: the largest blob of the non-background tone, after an opening.</summary>
    public static HiShape? FrameHiShape(Matcher.FrameSet frames, int f)
    {
        const int W = Matcher.HiW, H = Matcher.HiH;
        using var g = new Mat(H, W, MatType.CV_8UC1);
        for (int y = 0; y < H; y++) System.Runtime.InteropServices.Marshal.Copy(frames.Hi, f * Matcher.HiSize + y * W, g.Ptr(y), W);
        using var bin = new Mat();
        Cv2.Threshold(g, bin, 127, 255, ThresholdTypes.Binary);
        int borderLight = 0, border = 0;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                if (x == 0 || y == 0 || x == W - 1 || y == H - 1) { border++; if (bin.At<byte>(y, x) != 0) borderLight++; }
        bool light = borderLight * 2 < border;
        if (!light) Cv2.BitwiseNot(bin, bin);
        Cv2.MorphologyEx(bin, bin, MorphTypes.Open, K3);
        using var labels = new Mat(); using var stats = new Mat(); using var cents = new Mat();
        int n = Cv2.ConnectedComponentsWithStats(bin, labels, stats, cents, PixelConnectivity.Connectivity8);
        int best = -1, bestArea = (int)(MinShapeArea * W * H);
        for (int i = 1; i < n; i++)
        {
            int a = stats.At<int>(i, (int)ConnectedComponentsTypes.Area);
            if (a >= bestArea) { bestArea = a; best = i; }
        }
        if (best < 0) return null;
        var mask = new byte[W * H];
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                if (labels.At<int>(y, x) == best) mask[y * W + x] = 1;
        int bx = stats.At<int>(best, 0), by = stats.At<int>(best, 1), bw = stats.At<int>(best, 2), bh = stats.At<int>(best, 3);
        int px = Math.Max(3, (int)(bw * RegionPad)), py = Math.Max(3, (int)(bh * RegionPad));
        int x0 = Math.Max(0, bx - px), y0 = Math.Max(0, by - py), x1 = Math.Min(W, bx + bw + px), y1 = Math.Min(H, by + bh + py);
        return new HiShape(mask, new Rect(x0, y0, x1 - x0, y1 - y0), light);
    }

    /// <summary>
    /// The shape part, 0-100: the crop (96x72 grey, the frame's layout) is split into
    /// dark and light at its own Otsu level; its pixels of the shape's tone are compared
    /// with the frame's main shape inside the region around it (intersection over union).
    /// A round lake under a round apple scores near 100; a ragged or hazy patch less.
    /// </summary>
    public static unsafe float ShapeIoU(HiShape s, Mat gray96, Mat blur, Mat bin)
    {
        // Same result as OpenCV's 3x3 GaussianBlur + Otsu threshold (ShapeIoUCv; checked
        // by refinetest), without a dozen small OpenCV calls per version.
        const int W = Matcher.HiW, H = Matcher.HiH;
        byte* src = (byte*)gray96.DataPointer;
        long step = gray96.Step();
        byte* bl = stackalloc byte[W * H];
        int* hist = stackalloc int[256];
        new Span<int>(hist, 256).Clear();
        int* col = stackalloc int[W];   // vertical [1 2 1] sums of one row, then horizontal [1 2 1]
        for (int y = 0; y < H; y++)
        {
            byte* r0 = src + step * (y == 0 ? 1 : y - 1), r1 = src + step * y, r2 = src + step * (y == H - 1 ? H - 2 : y + 1);
            for (int x = 0; x < W; x++) col[x] = r0[x] + 2 * r1[x] + r2[x];
            byte* o = bl + y * W;
            int v0 = (col[1] + 2 * col[0] + col[1] + 8) >> 4;
            o[0] = (byte)v0; hist[v0]++;
            for (int x = 1; x < W - 1; x++)
            {
                int v = (col[x - 1] + 2 * col[x] + col[x + 1] + 8) >> 4;
                o[x] = (byte)v; hist[v]++;
            }
            int vl = (col[W - 2] + 2 * col[W - 1] + col[W - 2] + 8) >> 4;
            o[W - 1] = (byte)vl; hist[vl]++;
        }
        // Otsu, as OpenCV computes it.
        double scale = 1.0 / (W * H), mu = 0;
        for (int i = 0; i < 256; i++) mu += i * (double)hist[i];
        mu *= scale;
        double mu1 = 0, q1 = 0, maxSigma = 0; int thr = 0;
        for (int i = 0; i < 256; i++)
        {
            double pi = hist[i] * scale;
            mu1 *= q1; q1 += pi;
            double q2 = 1.0 - q1;
            if (Math.Min(q1, q2) < 1.1920928955078125e-07 || Math.Max(q1, q2) > 1.0 - 1.1920928955078125e-07) continue;
            mu1 = (mu1 + i * pi) / q1;
            double mu2 = (mu - q1 * mu1) / q2;
            double sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
            if (sigma > maxSigma) { maxSigma = sigma; thr = i; }
        }
        int inter = 0, uni = 0;
        var r = s.Region;
        fixed (byte* mk = s.Mask)
            for (int y = r.Y; y < r.Bottom; y++)
            {
                byte* br = bl + y * W, mr = mk + y * W;
                for (int x = r.X; x < r.Right; x++)
                {
                    int c = (br[x] > thr) == s.Light ? 1 : 0, m = mr[x];
                    inter += c & m; uni += c | m;
                }
            }
        return uni == 0 ? ShapeNeutral : 100f * inter / uni;
    }

    /// <summary>The shape part with OpenCV's blur and threshold (reference for ShapeIoU).</summary>
    public static unsafe float ShapeIoUCv(HiShape s, Mat gray96, Mat blur, Mat bin)
    {
        Cv2.GaussianBlur(gray96, blur, new Size(3, 3), 0);
        Cv2.Threshold(blur, bin, 0, 255, ThresholdTypes.Binary | ThresholdTypes.Otsu);
        int inter = 0, uni = 0, W = Matcher.HiW;
        var r = s.Region;
        for (int y = r.Y; y < r.Bottom; y++)
        {
            byte* row = (byte*)bin.Ptr(y);
            for (int x = r.X; x < r.Right; x++)
            {
                bool c = (row[x] != 0) == s.Light, m = s.Mask[y * W + x] != 0;
                if (c && m) inter++;
                if (c || m) uni++;
            }
        }
        return uni == 0 ? ShapeNeutral : 100f * inter / uni;
    }

    // ---------------- tile access ----------------

    sealed class TileCtx : IDisposable
    {
        readonly Mat gray0, empty0;
        readonly Dictionary<(bool, int, int), Mat> levels = new();
        /// <summary>Whether the image has any empty (no-data) pixels; if not, crops never need the edge check.</summary>
        public readonly bool HasEmpty;
        public TileCtx(Mat gray, Mat empty) { gray0 = gray; empty0 = empty; HasEmpty = Cv2.CountNonZero(empty) > 0; }

        public (int w, int h) Size(int t) => (t & 1) == 0 ? (gray0.Width, gray0.Height) : (gray0.Height, gray0.Width);

        /// <summary>Level j (each about half the previous) of the transformed grey or empty-pixel image.</summary>
        public Mat Level(bool empty, int t, int j)
        {
            if (levels.TryGetValue((empty, t, j), out var m)) return m;
            if (j == 0) m = Features.Transform(empty ? empty0 : gray0, t);
            else
            {
                var prev = Level(empty, t, j - 1);
                m = new Mat();
                Cv2.Resize(prev, m, new Size(Math.Max(1, prev.Width / 2), Math.Max(1, prev.Height / 2)), 0, 0, InterpolationFlags.Area);
            }
            return levels[(empty, t, j)] = m;
        }

        readonly Dictionary<(int, int), int[]> emptySums = new();

        /// <summary>
        /// Whether the empty-pixel level (t, j) is all zero inside the box x0..x1, y0..y1
        /// (level pixels, inclusive). A summed-area table per level makes it O(1).
        /// </summary>
        public unsafe bool EmptyFree(int t, int j, int x0, int y0, int x1, int y1)
        {
            if (!HasEmpty) return true;
            var lv = Level(true, t, j);
            int W = lv.Width, H = lv.Height;
            if (!emptySums.TryGetValue((t, j), out var s))
            {
                s = new int[(W + 1) * (H + 1)];
                for (int y = 0; y < H; y++)
                {
                    byte* row = (byte*)lv.Ptr(y);
                    int run = 0, o = (y + 1) * (W + 1) + 1, up = y * (W + 1) + 1;
                    for (int x = 0; x < W; x++)
                    {
                        run += row[x] != 0 ? 1 : 0;
                        s[o + x] = s[up + x] + run;
                    }
                }
                emptySums[(t, j)] = s;
            }
            x0 = Math.Clamp(x0, 0, W - 1); x1 = Math.Clamp(x1, 0, W - 1); y0 = Math.Clamp(y0, 0, H - 1); y1 = Math.Clamp(y1, 0, H - 1);
            int sum = s[(y1 + 1) * (W + 1) + x1 + 1] - s[y0 * (W + 1) + x1 + 1] - s[(y1 + 1) * (W + 1) + x0] + s[y0 * (W + 1) + x0];
            return sum == 0;
        }

        /// <summary>The smallest level on which a width of w full-res pixels is still at least target pixels.</summary>
        public int LevelFor(int t, double w, int target)
        {
            int j = 0;
            var (tw, _) = Size(t);
            while (j < 6 && w * (tw >> (j + 1)) / tw >= target && (tw >> (j + 1)) >= 8) j++;
            return j;
        }

        public void Dispose()
        {
            gray0.Dispose(); empty0.Dispose();
            foreach (var m in levels.Values) m.Dispose();
        }
    }

    /// <summary>
    /// Samples a rotated rectangle from a level image: output pixel (ox, oy) comes from
    /// full-res point O + R(phi) * ((ox+0.5) pp, (oy+0.5) pp).
    /// </summary>
    static void Warp(Mat level, double tw, double th, double ox0, double oy0, double pp, double phi,
                     int outW, int outH, InterpolationFlags interp, Mat dst)
    {
        double sx = level.Width / tw, sy = level.Height / th, c = Math.Cos(phi), s = Math.Sin(phi);
        var M = warpM ??= new Mat(2, 3, MatType.CV_64FC1);
        M.Set(0, 0, sx * pp * c); M.Set(0, 1, -sx * pp * s); M.Set(0, 2, sx * ox0 - 0.5 + sx * pp * (0.5 * c - 0.5 * s));
        M.Set(1, 0, sy * pp * s); M.Set(1, 1, sy * pp * c); M.Set(1, 2, sy * oy0 - 0.5 + sy * pp * (0.5 * s + 0.5 * c));
        Cv2.WarpAffine(level, dst, M, new Size(outW, outH), interp | InterpolationFlags.WarpInverseMap, BorderTypes.Replicate);
    }

    [ThreadStatic] static Mat? warpM;

    static (double x, double y) Corner(Pose p) =>
        (p.Cx - Math.Cos(p.Angle) * p.W / 2 + Math.Sin(p.Angle) * p.H / 2,
         p.Cy - Math.Sin(p.Angle) * p.W / 2 - Math.Cos(p.Angle) * p.H / 2);

    static bool Inside(Pose p, int tw, int th)
    {
        double c = Math.Cos(p.Angle), s = Math.Sin(p.Angle);
        foreach (var (u, v) in new[] { (-1, -1), (1, -1), (-1, 1), (1, 1) })
        {
            double x = p.Cx + c * u * p.W / 2 - s * v * p.H / 2, y = p.Cy + s * u * p.W / 2 + c * v * p.H / 2;
            if (x < -0.5 || y < -0.5 || x > tw + 0.5 || y > th + 0.5) return false;
        }
        return true;
    }

    /// <summary>Cuts a refined crop from a transformed full-resolution tile, for rendering.</summary>
    public static Mat Cut(Mat tile, Pose p, Size size)
    {
        var dst = new Mat();
        var (x0, y0) = Corner(p);
        Warp(tile, tile.Width, tile.Height, x0, y0, p.W / size.Width, p.Angle, size.Width, size.Height, InterpolationFlags.Cubic, dst);
        return dst;
    }

    // ---------------- scoring ----------------

    sealed class Buffers
    {
        public readonly Mat Gray = new(), Empty = new(), Tmp = new(), Region = new(), Blur = new(), Bin = new();
        public readonly sbyte[] Q = new sbyte[D];
        public readonly byte[] Mask = new byte[MD];
        public readonly float[] E = new float[D], ETmp = new float[D];
    }

    enum Reject { None, Outside, Small, Edge, Flat }

    sealed record Scored(Pose Pose, float[] Parts, float Percent, float Rank);

    static readonly long[] rejects = new long[5];

    // REFINEPROF=1: time each step of scoring a version (summed over all threads).
    static readonly bool Prof = Environment.GetEnvironmentVariable("REFINEPROF") != null;
    static readonly string[] ProfNames = { "sample empty-edge check", "sample picture", "brightness pattern", "tone mask",
                                           "edge map", "shape", "finding shapes to align" };
    static readonly long[] profTicks = new long[ProfNames.Length];
    static long scoreCalls, checksDone, checksSkipped;
    static long Tick() => Prof ? Stopwatch.GetTimestamp() : 0;
    static void Lap(int k, ref long t) { if (!Prof) return; long n = Stopwatch.GetTimestamp(); Interlocked.Add(ref profTicks[k], n - t); t = n; }

    static unsafe Scored? Score(TileCtx ctx, int t, Pose p, Matcher.FrameSet frames, int f, FrameInfo fi,
                                Weights w, Buffers b, double minW)
    {
        var (tw, th) = ctx.Size(t);
        Reject Fail(Reject r) { Interlocked.Increment(ref rejects[(int)r]); return r; }
        if (p.W < minW - 1e-6) { Fail(Reject.Small); return null; }
        if (!Inside(p, tw, th)) { Fail(Reject.Outside); return null; }
        if (Prof) Interlocked.Increment(ref scoreCalls);
        long tk = Tick();
        int j = ctx.LevelFor(t, p.W, SW);
        var (x0, y0) = Corner(p);
        bool edgeOut = false;
        // The edge check only matters where the crop's box (2 level pixels of margin, for
        // the interpolation) has empty pixels; elsewhere its result is always "fine".
        bool needCheck = false;
        if (ctx.HasEmpty)
        {
            var lv = ctx.Level(true, t, j);
            double sx = lv.Width / (double)tw, sy = lv.Height / (double)th, ca = Math.Abs(Math.Cos(p.Angle)), sa = Math.Abs(Math.Sin(p.Angle));
            double hx = (ca * p.W + sa * p.H) / 2, hy = (sa * p.W + ca * p.H) / 2;
            needCheck = !ctx.EmptyFree(t, j, (int)Math.Floor((p.Cx - hx) * sx) - 2, (int)Math.Floor((p.Cy - hy) * sy) - 2,
                                          (int)Math.Ceiling((p.Cx + hx) * sx) + 2, (int)Math.Ceiling((p.Cy + hy) * sy) + 2);
        }
        if (Prof && ctx.HasEmpty) Interlocked.Increment(ref needCheck ? ref checksDone : ref checksSkipped);
        if (needCheck)
        {
            Warp(ctx.Level(true, t, j), tw, th, x0, y0, p.W / SW, p.Angle, SW, SH, InterpolationFlags.Linear, b.Empty);
            edgeOut = Cv2.Mean(b.Empty).Val0 / 255.0 > MaxNodata;
        }
        Lap(0, ref tk);
        if (edgeOut) { Fail(Reject.Edge); return null; }
        Warp(ctx.Level(false, t, j), tw, th, x0, y0, p.W / SW, p.Angle, SW, SH, InterpolationFlags.Linear, b.Gray);
        Lap(1, ref tk);
        var (mean, std, scale) = Features.Compute(b.Gray, b.Q, b.Tmp);
        Lap(2, ref tk);
        if (std < Features.ContrastFloor || scale == 0) { Fail(Reject.Flat); return null; }
        Outline.MakeMaskFast((byte*)b.Gray.DataPointer, (int)b.Gray.Step(), b.Mask);
        Lap(3, ref tk);

        var parts = new float[Weights.AllNames.Length];
        double dot = 0;
        for (int k = 0; k < D; k++) dot += frames.Q[f * D + k] * (double)b.Q[k];
        parts[0] = (float)Math.Clamp((dot * frames.Scale[f] * scale + 1) * 50, 0, 100);
        double edgeRank = double.NaN;
        parts[1] = float.NaN;
        if (fi.Fe != null)
        {
            EdgeScore.Map(b.Q, scale, std, b.E, b.ETmp);
            double ratio = EdgeScore.Ratio(fi.Fe, fi.Ff, b.E);
            parts[1] = EdgeScore.Percent(ratio);
            edgeRank = 50 + 50 * ratio;
        }
        Lap(4, ref tk);
        parts[2] = Outline.ToneAgreement(frames.Mask.AsSpan(f * MD, MD), b.Mask);
        const int S = Weights.ShapeIndex;
        parts[S] = fi.Hi != null ? ShapeIoU(fi.Hi, b.Gray, b.Blur, b.Bin) : float.NaN;
        Lap(5, ref tk);
        Span<float> c = stackalloc float[Extras.Count];
        Extras.Crop(new CropMeta { Std = std }, c);
        Extras.Parts(c, parts.AsSpan(Weights.CoreCount, Extras.Count));
        return new Scored(p, parts, MatchPercent(w, parts), (float)RankScore(w, parts, edgeRank));
    }

    /// <summary>
    /// Matching score: weighted average of the core parts. A frame without a main shape
    /// has no shape part, so it is left out (with its weight); edge as before.
    /// </summary>
    static float MatchPercent(Weights w, float[] parts)
    {
        const int S = Weights.ShapeIndex;
        double core = w.Ncc * parts[0] + w.Tone * parts[2] + (float.IsNaN(parts[1]) ? 0 : w.Edge * parts[1]);
        double sum = w.Sum;
        if (!float.IsNaN(parts[S])) { core += w.Shape * parts[S]; sum += w.Shape; }
        return (float)Math.Clamp(core / Math.Max(sum, 1e-9), 0, 100);
    }

    /// <summary>Ranking score: core parts (edge unclamped, missing shape neutral) plus extras, over all core weights.</summary>
    static double RankScore(Weights w, float[] parts, double edgeRank)
    {
        const int S = Weights.ShapeIndex;
        double rank = w.Ncc * parts[0] + w.Tone * parts[2] + (double.IsNaN(edgeRank) ? 0 : w.Edge * edgeRank)
                    + w.Shape * (float.IsNaN(parts[S]) ? ShapeNeutral : parts[S]);
        var ex = w.Extra;
        for (int k = 0; k < ex.Length; k++) rank += ex[k] * parts[Weights.CoreCount + k];
        return rank / w.FullSum;
    }

    // ---------------- shapes ----------------

    static readonly Mat K3 = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(3, 3));

    /// <summary>The largest blobs of a 0/255 image (after an opening), as moments in pixel coordinates.</summary>
    static List<Shape> Shapes(Mat bin, int maxN, double minArea)
    {
        Cv2.MorphologyEx(bin, bin, MorphTypes.Open, K3);
        using var labels = new Mat(); using var stats = new Mat(); using var cents = new Mat();
        int n = Cv2.ConnectedComponentsWithStats(bin, labels, stats, cents, PixelConnectivity.Connectivity8);
        var order = Enumerable.Range(1, Math.Max(0, n - 1))
            .Select(i => (i, area: stats.At<int>(i, (int)ConnectedComponentsTypes.Area)))
            .Where(x => x.area >= minArea).OrderByDescending(x => x.area).Take(maxN).ToList();
        var res = new List<Shape>();
        foreach (var (i, area) in order)
        {
            double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
            for (int y = 0; y < labels.Rows; y++)
                for (int x = 0; x < labels.Cols; x++)
                    if (labels.At<int>(y, x) == i) { sx += x; sy += y; sxx += (double)x * x; syy += (double)y * y; sxy += (double)x * y; }
            double cx = sx / area, cy = sy / area;
            double mu20 = sxx / area - cx * cx, mu02 = syy / area - cy * cy, mu11 = sxy / area - cx * cy;
            double theta = 0.5 * Math.Atan2(2 * mu11, mu20 - mu02);
            double tr = mu20 + mu02, det = Math.Sqrt(Math.Max(0, (mu20 - mu02) * (mu20 - mu02) / 4 + mu11 * mu11));
            double l1 = tr / 2 + det, l2 = Math.Max(1e-9, tr / 2 - det);
            res.Add(new Shape(cx, cy, area, theta, Math.Sqrt(l1 / l2)));
        }
        return res;
    }

    static FrameInfo FrameShape(Matcher.FrameSet frames, int f)
    {
        var fi = new FrameInfo();
        var e = new float[D];
        double ff = EdgeScore.FrameMap(frames, f, e, new float[D]);
        if (ff >= EdgeScore.MinEnergy) { fi.Fe = e; fi.Ff = ff; }

        var mask = frames.Mask.AsSpan(f * MD, MD);
        int borderLight = 0, border = 0;
        for (int y = 0; y < Outline.MH; y++)
            for (int x = 0; x < Outline.MW; x++)
                if (x == 0 || y == 0 || x == Outline.MW - 1 || y == Outline.MH - 1) { border++; borderLight += mask[y * Outline.MW + x]; }
        bool shapeLight = borderLight * 2 < border;   // background = the tone with more border pixels
        using var bin = new Mat(Outline.MH, Outline.MW, MatType.CV_8UC1);
        for (int i = 0; i < MD; i++) bin.Set(i / Outline.MW, i % Outline.MW, (byte)(((mask[i] != 0) == shapeLight) ? 255 : 0));
        var s = Shapes(bin, 1, MinShapeArea * MD);
        if (s.Count > 0) { fi.Main = s[0]; fi.MainLight = shapeLight; }
        fi.Hi = FrameHiShape(frames, f);
        return fi;
    }

    /// <summary>Same-tone blobs around a crop, in full-resolution transformed-tile coordinates.</summary>
    static List<Shape> TileShapes(TileCtx ctx, int t, Pose basePose, bool light, Buffers b)
    {
        var (tw, th) = ctx.Size(t);
        double pp = basePose.W / RW;
        double x0 = Math.Max(0, basePose.Cx - RegionScale * basePose.W / 2), x1 = Math.Min(tw, basePose.Cx + RegionScale * basePose.W / 2);
        double y0 = Math.Max(0, basePose.Cy - RegionScale * basePose.H / 2), y1 = Math.Min(th, basePose.Cy + RegionScale * basePose.H / 2);
        int ow = (int)((x1 - x0) / pp), oh = (int)((y1 - y0) / pp);
        if (ow < RW / 2 || oh < RW / 2) return new();
        int j = ctx.LevelFor(t, basePose.W, RW);
        Warp(ctx.Level(false, t, j), tw, th, x0, y0, pp, 0, ow, oh, InterpolationFlags.Linear, b.Region);
        Cv2.GaussianBlur(b.Region, b.Region, new Size(3, 3), 0);
        // The crop's own Otsu level, so the shapes are the ones the crop was scored with.
        int cx0 = Math.Clamp((int)((basePose.Cx - basePose.W / 2 - x0) / pp), 0, ow - 1);
        int cy0 = Math.Clamp((int)((basePose.Cy - basePose.H / 2 - y0) / pp), 0, oh - 1);
        int cw = Math.Clamp(RW, 1, ow - cx0), ch = Math.Clamp(RW * 3 / 4, 1, oh - cy0);
        double thr;
        using (var sub = new Mat(b.Region, new Rect(cx0, cy0, cw, ch)))
        using (var junk = new Mat())
            thr = Cv2.Threshold(sub, junk, 0, 255, ThresholdTypes.Binary | ThresholdTypes.Otsu);
        using var bin = new Mat();
        Cv2.Threshold(b.Region, bin, thr, 255, light ? ThresholdTypes.Binary : ThresholdTypes.BinaryInv);
        return Shapes(bin, 3, MinShapeArea * RW * RW * 0.75)
            .Select(s => new Shape(x0 + (s.Cx + 0.5) * pp, y0 + (s.Cy + 0.5) * pp, s.Area * pp * pp, s.Theta, s.Ratio)).ToList();
    }

    /// <summary>Crops that put tile shape s where the frame's main shape is.</summary>
    static IEnumerable<Pose> Align(Shape s, Shape m, int tw, int th, double minW)
    {
        double fx = (m.Cx + 0.5) / Outline.MW - 0.5, fy = (m.Cy + 0.5) / Outline.MW - 0.375;   // in crop widths
        double fa = m.Area / (Outline.MW * (double)Outline.MW);
        double w0 = Math.Sqrt(s.Area / fa);
        var angles = s.Ratio >= RoundRatio && m.Ratio >= RoundRatio
            ? new[] { s.Theta - m.Theta, s.Theta - m.Theta + Math.PI } : new[] { 0.0 };
        foreach (var a0 in angles)
        {
            double a = Math.Atan2(Math.Sin(a0), Math.Cos(a0));
            double c = Math.Cos(a), sn = Math.Sin(a), w = Math.Max(w0, minW);
            Pose At(double wd) => new(s.Cx - wd * (c * fx - sn * fy), s.Cy - wd * (sn * fx + c * fy), wd, a);
            var p = At(w);
            double hx = (Math.Abs(c) * p.W + Math.Abs(sn) * p.H) / 2, hy = (Math.Abs(sn) * p.W + Math.Abs(c) * p.H) / 2;
            double fit = Math.Min(tw / (2 * hx), th / (2 * hy));
            if (fit < 1) { p = At(p.W * fit * 0.999); hx *= fit * 0.999; hy *= fit * 0.999; }
            if (p.W < minW) continue;
            yield return p with { Cx = Math.Clamp(p.Cx, hx, tw - hx), Cy = Math.Clamp(p.Cy, hy, th - hy) };
        }
    }

    static long aligned, polished, improved;

    /// <summary>Best version of one candidate: unchanged, aligned versions, then a small polish.</summary>
    static (Scored? baseScore, Scored? best) RefineOne(TileCtx ctx, int t, Pose basePose, Matcher.FrameSet frames,
                                                         int f, FrameInfo fi, Weights w, Buffers b, Scored? known = null)
    {
        double minW = Math.Min(MinSourceW, basePose.W);
        var start = known ?? Score(ctx, t, basePose, frames, f, fi, w, b, minW);
        if (start == null) return (null, null);
        var best = start;
        var (tw, th) = ctx.Size(t);
        long tk = Tick();
        var tileShapes = fi.Main != null ? TileShapes(ctx, t, basePose, fi.MainLight, b) : new();
        Lap(6, ref tk);
        if (fi.Main is { } m)
            foreach (var s in tileShapes)
                foreach (var p in Align(s, m, tw, th, minW))
                    if (Score(ctx, t, p, frames, f, fi, w, b, minW) is { } sc && sc.Rank > best.Rank) best = sc;
        if (best != start) Interlocked.Increment(ref aligned);

        // Polish: coordinate steps in position, size and angle, halving when nothing helps.
        double dPos = 0.04, dScale = 0.08, dAng = 6 * Math.PI / 180;
        var beforePolish = best;
        for (int halvings = 0, round = 0; halvings < 3 && round < 8; round++)
        {
            bool better = false;
            var p = best.Pose;
            var tries = new[]
            {
                p with { Cx = p.Cx + dPos * p.W }, p with { Cx = p.Cx - dPos * p.W },
                p with { Cy = p.Cy + dPos * p.W }, p with { Cy = p.Cy - dPos * p.W },
                p with { W = p.W * (1 + dScale) }, p with { W = p.W / (1 + dScale) },
                p with { Angle = p.Angle + dAng }, p with { Angle = p.Angle - dAng },
            };
            foreach (var q in tries)
                if (Score(ctx, t, q, frames, f, fi, w, b, minW) is { } sc && sc.Rank > best.Rank) { best = sc; better = true; }
            if (!better) { dPos /= 2; dScale /= 2; dAng /= 2; halvings++; }
        }
        if (best != beforePolish) Interlocked.Increment(ref polished);
        if (best.Rank > start.Rank + 1e-4) Interlocked.Increment(ref improved);
        return (start, best);
    }

    static TileCtx? OpenTile(string path)
    {
        using var img = Cv2.ImRead(path, ImreadModes.Color);
        if (img.Empty()) return null;
        var gray = img.CvtColor(ColorConversionCodes.BGR2GRAY);
        var ch = img.Split();
        using var maxc = new Mat();
        Cv2.Max(ch[0], ch[1], maxc);
        Cv2.Max(maxc, ch[2], maxc);
        foreach (var c in ch) c.Dispose();
        var empty = new Mat();
        Cv2.Threshold(maxc, empty, NodataLevel, 255, ThresholdTypes.BinaryInv);
        return new TileCtx(gray, empty);
    }

    // ---------------- the command ----------------

    public static void Run()
    {
        var sw = Stopwatch.StartNew();
        var inv = CultureInfo.InvariantCulture;
        var lines = File.ReadAllLines(Paths.Matches);
        var header = lines[0].Split(',');
        int Col(string n) => Array.IndexOf(header, n);
        if (Col("angle") >= 0) throw new Exception("matches.csv is already refined. Run match first, then refine.");
        int cPct = Col("percent"), cRank = Col("rankscore"), cMethod = Col("method");
        var partCols = Weights.AllNames.Select(Col).ToArray();
        var rows = lines.Skip(1).Select(l => l.Split(',')).ToList();
        string method = rows[0][cMethod];
        var w = Weights.Parse(method) ?? throw new Exception($"Can't read the weights from '{method}'.");
        Console.WriteLine($"Refining {Path.GetFileName(Paths.Matches)} ({w}).");

        var frames = Matcher.LoadFrames();
        int lastFrame = rows.Max(r => int.Parse(r[0]));
        if (lastFrame >= frames.Count)
            throw new Exception($"{Path.GetFileName(Paths.Matches)} has frames up to {lastFrame}, but {Path.GetFileName(Paths.Video)} " +
                                $"has only {frames.Count}: it was matched with another video. Give that video with --video.");
        var shapedFrames = rows.Where(r => r[3] == "0").Select(r => int.Parse(r[0])).Distinct().ToArray();
        var infos = new System.Collections.Concurrent.ConcurrentDictionary<int, FrameInfo>();
        Parallel.ForEach(shapedFrames, f => infos[f] = FrameShape(frames, f));
        Console.WriteLine($"{infos.Values.Count(i => i.Main != null)} of {shapedFrames.Length} frames have a main shape to align; " +
                          $"{infos.Values.Count(i => i.Hi != null)} get a shape score.");

        var results = new (Scored? b, Scored? r)[rows.Count];
        long decodeTicks = 0, done = 0;
        Array.Clear(rejects); aligned = polished = improved = decoded = 0;
        Array.Clear(profTicks); scoreCalls = 0;
        (int f, int t, Pose p) Cand(int i)
        {
            var r = rows[i];
            int x = int.Parse(r[6]), y = int.Parse(r[7]), cw = int.Parse(r[8]), ch = int.Parse(r[9]);
            return (int.Parse(r[0]), int.Parse(r[5]), new Pose(x + cw / 2.0, y + ch / 2.0, cw, 0));
        }
        void EachTile(IEnumerable<int> which, Action<TileCtx, Buffers, int> work, string what)
        {
            var groups = which.GroupBy(i => rows[i][4]).ToList();
            long n = 0, tiles = 0;
            Parallel.ForEach(groups, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, g =>
            {
                var t0 = Stopwatch.GetTimestamp();
                using var ctx = OpenTile(Path.Combine(Paths.Root, g.Key));
                Interlocked.Add(ref decodeTicks, Stopwatch.GetTimestamp() - t0);
                if (ctx == null) return;
                var b = new Buffers();
                foreach (var i in g) work(ctx, b, i);
                long c = Interlocked.Add(ref n, g.Count());
                if (Interlocked.Increment(ref tiles) % 500 == 0) Console.WriteLine($"  {what}: {tiles}/{groups.Count} images, {c:N0} candidates");
            });
            decoded += groups.Count;
        }
        var shapedRows = Enumerable.Range(0, rows.Count).Where(i => rows[i][3] == "0").ToList();
        // (Refining only the best few per frame by their unchanged score was tried: only 63%
        // of the final winners are among the unchanged top 12, so every candidate is refined.)
        EachTile(shapedRows, (ctx, b, i) =>
        {
            var (f, t, p) = Cand(i);
            results[i] = RefineOne(ctx, t, p, frames, f, infos[f], w, b);
        }, "refining");
        done = shapedRows.Count;
        double decodeS = decodeTicks / (double)Stopwatch.Frequency / Environment.ProcessorCount;

        // ---- write: each frame's candidates re-sorted by the refined ranking score ----
        var outName = method + "-ref";
        var path = Paths.Matches;   // the unrefined lines are already read
        int changedBest = 0, shapedCount = 0;
        var topShape = new List<double>();
        var shifts = new List<double>(); var zooms = new List<double>(); var angles = new List<double>();
        using (var o = new StreamWriter(path))
        {
            o.WriteLine(lines[0] + ",angle,cx,cy,cw");
            foreach (var frameRows in Enumerable.Range(0, rows.Count).GroupBy(i => rows[i][0]))
            {
                var ordered = frameRows.Select(i =>
                {
                    var (bs, rs) = results[i];
                    // Rows refine couldn't score keep the search's ranking score, put on the
                    // same scale (shape neutral, over all core weights).
                    double key = rs != null ? rs.Rank
                        : rows[i][cRank] is { Length: > 0 } v ? (double.Parse(v, inv) * w.Sum + w.Shape * ShapeNeutral) / w.FullSum : -1e9;
                    return (i, bs, rs, key);
                }).OrderByDescending(z => z.key).ToList();
                if (rows[ordered[0].i][3] == "0")
                {
                    shapedCount++;
                    var top = ordered[0];
                    if (top.i != frameRows.First()) changedBest++;
                    if (top.rs != null && !float.IsNaN(top.rs.Parts[Weights.ShapeIndex])) topShape.Add(top.rs.Parts[Weights.ShapeIndex]);
                    if (top.rs != null && top.bs != null)
                    {
                        var bp = top.bs.Pose; var rp = top.rs.Pose;
                        if (rp != bp)
                        {
                            shifts.Add(Math.Sqrt(Math.Pow(rp.Cx - bp.Cx, 2) + Math.Pow(rp.Cy - bp.Cy, 2)) / bp.W);
                            zooms.Add(bp.W / rp.W);
                            angles.Add(Math.Abs(rp.Angle) * 180 / Math.PI);
                        }
                    }
                }
                int rank = 0;
                foreach (var (i, bs, rs, key) in ordered)
                {
                    var r = (string[])rows[i].Clone();
                    r[1] = (rank++).ToString(inv);
                    r[cMethod] = outName;
                    double cx = int.Parse(r[6]) + int.Parse(r[8]) / 2.0, cy = int.Parse(r[7]) + int.Parse(r[9]) / 2.0, cw = int.Parse(r[8]), ang = 0;
                    if (rs != null)
                    {
                        r[cPct] = rs.Percent.ToString("F2", inv);
                        for (int k = 0; k < partCols.Length; k++)
                            if (partCols[k] >= 0) r[partCols[k]] = float.IsNaN(rs.Parts[k]) ? "" : rs.Parts[k].ToString("F1", inv);
                        r[cRank] = rs.Rank.ToString("F2", inv);
                        (cx, cy, cw, ang) = (rs.Pose.Cx, rs.Pose.Cy, rs.Pose.W, rs.Pose.Angle * 180 / Math.PI);
                    }
                    else if (key > -1e8) r[cRank] = key.ToString("F2", inv);   // same scale as the refined rows
                    o.WriteLine(string.Join(",", r) + string.Create(inv, $",{ang:F2},{cx:F1},{cy:F1},{cw:F1}"));
                }
            }
        }

        int cands = results.Count(z => z.b != null);
        // Re-scoring unchanged crops here vs the index's scores (both should agree closely).
        var diffs = Enumerable.Range(0, 3).Select(k => new List<double>()).ToArray();
        for (int i = 0; i < rows.Count; i++)
            if (results[i].b is { } bs0)
                for (int k = 0; k < 3; k++)
                    if (partCols[k] >= 0 && double.TryParse(rows[i][partCols[k]], NumberStyles.Float, inv, out double iv) && !float.IsNaN(bs0.Parts[k]))
                        diffs[k].Add(Math.Abs(iv - bs0.Parts[k]));
        Console.WriteLine("  unchanged crops re-scored vs the index (mean difference, points): " + string.Join(", ",
            Enumerable.Range(0, 3).Where(k => diffs[k].Count > 0).Select(k => $"{Weights.AllNames[k]} {diffs[k].Average():F2}")));
        Console.WriteLine($"Refined {cands:N0} candidates from {rows.Where(r => r[3] == "0").Select(r => r[4]).Distinct().Count()} images in {sw.Elapsed.TotalSeconds:F1}s " +
                          $"(about {decodeS:F1}s of it reading images).");
        Console.WriteLine($"  improved: {improved:N0} ({100.0 * improved / Math.Max(1, cands):F0}%): " +
                          $"shape alignment helped {aligned:N0}, the small polish {polished:N0}");
        Console.WriteLine($"  best crop changed to another candidate in {changedBest} of {shapedCount} frames");
        if (topShape.Count > 0)
        {
            var ts = topShape.OrderBy(v => v).ToList();
            Console.WriteLine($"  shape of each frame's best crop ({ts.Count} frames with a shape score): median {ts[ts.Count / 2]:F1}%, " +
                              $"weakest 10% below {ts[ts.Count / 10]:F1}%");
        }
        if (shifts.Count > 0)
        {
            static double Med(List<double> l) { var s = l.OrderBy(v => v).ToList(); return s[s.Count / 2]; }
            static double P90(List<double> l) { var s = l.OrderBy(v => v).ToList(); return s[(int)(s.Count * 0.9)]; }
            Console.WriteLine($"  best crops that moved: {shifts.Count} — shift median {Med(shifts):P0} of the width (90%: {P90(shifts):P0}), " +
                              $"zoom median {Med(zooms):F2}x (90%: {P90(zooms):F2}x), angle median {Med(angles):F0} deg (90%: {P90(angles):F0} deg)");
        }
        Console.WriteLine($"  versions rejected: outside the image {rejects[1]:N0}, under {MinSourceW} px {rejects[2]:N0}, " +
                          $"swath edge {rejects[3]:N0}, too flat {rejects[4]:N0}");
        if (Prof)
        {
            double tot = profTicks.Sum();
            Console.WriteLine($"  profile ({scoreCalls:N0} versions scored, {tot / Stopwatch.Frequency:F0} thread-seconds in the steps below; " +
                              $"empty-edge sample needed {checksDone:N0}, skipped {checksSkipped:N0}, image without empty edge {scoreCalls - checksDone - checksSkipped:N0}):");
            for (int k = 0; k < ProfNames.Length; k++)
                Console.WriteLine($"    {ProfNames[k],-26} {profTicks[k] / (double)Stopwatch.Frequency,7:F1}s  {100 * profTicks[k] / tot,4:F0}%");
            // Per candidate: search rank, rank score unchanged, rank score refined (to set the pruning margin).
            using var dbg = new StreamWriter(Path.Combine(Paths.Data, "refine_debug.csv"));
            dbg.WriteLine("row,frame,searchrank,base,refined");
            for (int i = 0; i < rows.Count; i++)
                if (results[i].b is { } bs1 && results[i].r is { } rs1)
                    dbg.WriteLine(string.Create(inv, $"{i},{rows[i][0]},{rows[i][1]},{bs1.Rank:F3},{rs1.Rank:F3}"));
        }
        Console.WriteLine($"Wrote {path}");
    }

    static long decoded;

    // ---------------- self-test ----------------

    /// <summary>
    /// Puts a frame's own shape into a fake tile at a known place, size and angle,
    /// starts from a crop that is off, and checks that alignment finds it again.
    /// </summary>
    public static void SelfTest()
    {
        var frames = Matcher.LoadFrames();
        {
            // The C# shape part must equal the OpenCV one: frames' own images (shifted
            // against other frames' shapes) and random noise of several smoothnesses.
            var rnd = new Random(7);
            int same = 0, total = 0; double worst = 0;
            using var g = new Mat(Matcher.HiH, Matcher.HiW, MatType.CV_8UC1);
            using var blur = new Mat(); using var bin = new Mat();
            for (int k = 0; k < 4000; k++)
            {
                int f = rnd.Next(frames.Count);
                var hs = FrameHiShape(frames, f);
                if (hs == null) continue;
                if (k % 2 == 0)
                {
                    int src = rnd.Next(frames.Count);
                    for (int y = 0; y < Matcher.HiH; y++)
                        System.Runtime.InteropServices.Marshal.Copy(frames.Hi, src * Matcher.HiSize + y * Matcher.HiW, g.Ptr(y), Matcher.HiW);
                }
                else
                {
                    Cv2.Randu(g, new Scalar(rnd.Next(0, 100)), new Scalar(rnd.Next(120, 256)));
                    int ks = 1 + 2 * rnd.Next(0, 6);
                    if (ks > 1) Cv2.GaussianBlur(g, g, new Size(ks, ks), 0);
                }
                float a = ShapeIoU(hs, g, blur, bin), c = ShapeIoUCv(hs, g, blur, bin);
                total++; if (a == c) same++; worst = Math.Max(worst, Math.Abs(a - c));
            }
            Console.WriteLine($"shape part, C# vs OpenCV: identical in {same} of {total} tests (largest difference {worst:F3} points)");
        }
        var w = new Weights(1, 1, 1);
        var picks = new List<int>();
        for (int f = 300; f < frames.Count && picks.Count < 4; f += 700)
        {
            var fi = FrameShape(frames, f);
            if (fi.Main is { } m && m.Area > 0.05 * MD && m.Area < 0.4 * MD && m.Ratio > 1.6) picks.Add(f);
        }
        foreach (int f in picks)
        {
            var fi = FrameShape(frames, f);
            var truth = new Pose(820, 610, 520, 25 * Math.PI / 180);
            // Fake tile: the frame's mask (dark 50 / light 200), drawn at the true pose.
            using var maskImg = new Mat(Outline.MH, Outline.MW, MatType.CV_8UC1);
            for (int i = 0; i < MD; i++) maskImg.Set(i / Outline.MW, i % Outline.MW, (byte)(frames.Mask[f * MD + i] != 0 ? 200 : 50));
            var gray = new Mat(1300, 1700, MatType.CV_8UC1, new Scalar(frames.Mask[f * MD] != 0 ? 200 : 50));
            {
                // forward map: frame pixel (u, v) -> tile point; warp with the inverse
                double pp = truth.W / Outline.MW, c = Math.Cos(truth.Angle), s = Math.Sin(truth.Angle);
                var (x0, y0) = Corner(truth);
                using var M = new Mat(2, 3, MatType.CV_64FC1);
                // tile = O + R * ((u + 0.5) pp, (v + 0.5) pp)  ->  u = R^T (tile - O) / pp - 0.5
                M.Set(0, 0, c / pp); M.Set(0, 1, s / pp); M.Set(0, 2, (-c * x0 - s * y0) / pp - 0.5);
                M.Set(1, 0, -s / pp); M.Set(1, 1, c / pp); M.Set(1, 2, (s * x0 - c * y0) / pp - 0.5);
                using var tmp = new Mat();
                Cv2.WarpAffine(maskImg, tmp, M, gray.Size(), InterpolationFlags.Linear | InterpolationFlags.WarpInverseMap, BorderTypes.Constant, new Scalar(0));
                using var inside = new Mat();
                // Only overwrite inside the drawn rectangle.
                using var ones = new Mat(maskImg.Size(), MatType.CV_8UC1, new Scalar(255));
                Cv2.WarpAffine(ones, inside, M, gray.Size(), InterpolationFlags.Nearest | InterpolationFlags.WarpInverseMap, BorderTypes.Constant, new Scalar(0));
                tmp.CopyTo(gray, inside);
            }
            var empty = new Mat(gray.Size(), MatType.CV_8UC1, new Scalar(0));
            using var ctx = new TileCtx(gray, empty);
            var start = new Pose(truth.Cx + 70, truth.Cy - 50, 430, 0);
            var (bs, best) = RefineOne(ctx, 0, start, frames, f, fi, w, new Buffers());
            if (bs == null || best == null) { Console.WriteLine($"frame {f}: could not score (rejects: {string.Join(",", rejects)})"); continue; }
            var p = best.Pose;
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"frame {f}: start score {bs.Percent:F1}% -> {best.Percent:F1}%   found centre ({p.Cx:F0},{p.Cy:F0}) width {p.W:F0} angle {p.Angle * 180 / Math.PI:F1} deg   " +
                $"(true ({truth.Cx:F0},{truth.Cy:F0}) {truth.W:F0} {truth.Angle * 180 / Math.PI:F0} deg)"));
        }
    }
}
