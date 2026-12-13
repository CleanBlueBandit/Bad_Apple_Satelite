using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using OpenCvSharp;

/// <summary>
/// Cuts every downloaded tile into many 4:3 crops (3 sizes, sliding
/// window, 8 rotations/mirrors) and appends their features to index/.
/// Incremental: tiles already in index/tiles.txt are skipped, so it can
/// run again while the downloader keeps adding tiles.
/// </summary>
static class Indexer
{
    // Crop widths as a fraction of the tile's side, with the sliding-window
    // step as a fraction of crop width. No crop is narrower than ~200 source
    // pixels; smaller would look blurry at 480x360.
    //   343 px thumbnails: 3 sizes, ~50 windows per orientation
    //   1024 px previews:  5 sizes, ~470 windows per orientation
    static readonly double[] ScalesSmall = { 0.58, 0.76, 0.99 };
    const int StrideDivSmall = 6;
    static readonly double[] ScalesLarge = { 0.2, 0.3, 0.45, 0.65, 0.99 };
    const int StrideDivLarge = 4;
    const int SW = 96, SH = 72;          // pyramid crop size: 3x the feature size, = the mask cleanup size
    const int LargeImage = 600;         // images with a side >= this use the large set

    // Crops with less contrast than Features.ContrastFloor are never used for
    // shaped frames, so most aren't stored. Only near-uniform ones are kept
    // (for all-black / all-white frames), a few per tile.
    const float UniformStd = 10f;
    const int MaxUniformPerTile = 16;
    const double MaxNodata = 0.01;      // drop crops with >1% empty (black) swath edge
    const int NodataLevel = 8;          // JPEG "black" is not exactly 0
    const int BatchSize = 256;

    public static void Run()
    {
        Directory.CreateDirectory(Paths.Index);
        var done = File.Exists(Paths.TileList)
            ? File.ReadAllLines(Paths.TileList).ToList()
            : new List<string>();
        RepairTail(done.Count);
        var doneSet = new HashSet<string>(done, StringComparer.OrdinalIgnoreCase);

        var todo = ReadManifest()
            .Where(f => !doneSet.Contains(f) && File.Exists(Path.Combine(Paths.Root, f)))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToList();
        Console.WriteLine($"Indexed tiles: {done.Count}. New tiles to index: {todo.Count}.");
        if (todo.Count == 0) return;

        long crops = new FileInfo(Paths.Meta).Exists ? new FileInfo(Paths.Meta).Length / Marshal.SizeOf<CropMeta>() : 0;
        var sw = Stopwatch.StartNew();
        using var meta = new FileStream(Paths.Meta, FileMode.Append, FileAccess.Write);
        using var feats = new FileStream(Paths.Feats, FileMode.Append, FileAccess.Write);
        using var masks = new FileStream(Paths.Masks, FileMode.Append, FileAccess.Write);
        using var list = new StreamWriter(Paths.TileList, append: true);

        for (int b = 0; b < todo.Count; b += BatchSize)
        {
            var batch = todo.Skip(b).Take(BatchSize).ToList();
            var results = new (List<CropMeta> m, List<sbyte[]> f, List<byte[]> k)[batch.Count];
            Parallel.For(0, batch.Count, i => results[i] = ProcessTile(Path.Combine(Paths.Root, batch[i])));

            // Write features first, tile list last: if interrupted, RepairTail
            // trims crops whose tile never made it into tiles.txt.
            for (int i = 0; i < batch.Count; i++)
            {
                int tileId = done.Count;
                var (ms, fs, ks) = results[i];
                for (int j = 0; j < ms.Count; j++)
                {
                    var m = ms[j];
                    m.Tile = tileId;
                    meta.Write(MemoryMarshal.AsBytes(new ReadOnlySpan<CropMeta>(in m)));
                    feats.Write(MemoryMarshal.AsBytes(fs[j].AsSpan()));
                    masks.Write(ks[j]);
                }
                crops += ms.Count;
                done.Add(batch[i]);
            }
            meta.Flush(); feats.Flush(); masks.Flush();
            foreach (var f in batch) list.WriteLine(f);
            list.Flush();

            int n = Math.Min(b + BatchSize, todo.Count);
            Console.WriteLine($"  {n}/{todo.Count} tiles, {crops:N0} crops total, " +
                              $"{n / sw.Elapsed.TotalSeconds:F0} tiles/s");
        }
        Console.WriteLine($"Done in {sw.Elapsed.TotalSeconds:F1}s. Index: {done.Count} tiles, {crops:N0} crops.");
    }

    /// <summary>Old vs new ProcessTile on the same tiles: same crops, near-identical features and masks?</summary>
    static void Compare(List<string> tiles)
    {
        int onlyOld = 0, onlyNew = 0, both = 0, flips = 0;
        var cos = new List<double>(); double maskAgree = 0; int maskN = 0;
        var ma = new byte[Outline.MD]; var mb = new byte[Outline.MD];
        foreach (var t in tiles)
        {
            var path = Path.Combine(Paths.Root, t);
            var (om, of, ok) = ProcessTileOld(path);
            var (nm, nf, nk) = ProcessTile(path);
            var idx = new Dictionary<(int, int, int, int), int>();
            for (int i = 0; i < nm.Count; i++) idx[(nm[i].Transform, nm[i].X, nm[i].Y, nm[i].W)] = i;
            var seen = new HashSet<int>();
            for (int i = 0; i < om.Count; i++)
            {
                if (!idx.TryGetValue((om[i].Transform, om[i].X, om[i].Y, om[i].W), out int j)) { onlyOld++; continue; }
                seen.Add(j); both++;
                if ((om[i].Std >= Features.ContrastFloor) != (nm[j].Std >= Features.ContrastFloor)) flips++;
                double d = 0, a2 = 0, b2 = 0;
                for (int k = 0; k < Features.D; k++) { d += of[i][k] * nf[j][k]; a2 += of[i][k] * of[i][k]; b2 += nf[j][k] * nf[j][k]; }
                if (a2 > 0 && b2 > 0) cos.Add(d / Math.Sqrt(a2 * b2));
                if (om[i].Std >= Features.ContrastFloor && nm[j].Std >= Features.ContrastFloor)
                {
                    Outline.Unpack(ok[i], ma); Outline.Unpack(nk[j], mb);
                    int same = 0; for (int k = 0; k < Outline.MD; k++) if (ma[k] == mb[k]) same++;
                    maskAgree += (double)same / Outline.MD; maskN++;
                }
            }
            onlyNew += nm.Count - seen.Count;
        }
        cos.Sort();
        Console.WriteLine($"  compare on {tiles.Count} tiles: {both:N0} shared crops, only old {onlyOld}, only new {onlyNew}, " +
                          $"contrast-floor flips {flips}");
        if (cos.Count > 0)
            Console.WriteLine($"  feature cosine: median {cos[cos.Count / 2]:F4}, 1st percentile {cos[cos.Count / 100]:F4}, min {cos[0]:F4}; " +
                              $"mask agreement {100 * maskAgree / Math.Max(maskN, 1):F1}%");
    }

    /// <summary>Times ProcessTile on unindexed tiles without writing anything (for tuning).</summary>
    public static void Bench(int n)
    {
        // MASKTEST=1: check the fast mask code is bit-identical to the OpenCV version.
        if (Environment.GetEnvironmentVariable("MASKTEST") != null)
        {
            // Real crops from levels of a few large and small tiles, compared fast vs OpenCV.
            var files = ReadManifest().Where(f => f.EndsWith(".png")).Take(15)
                        .Concat(ReadManifest().Where(f => !f.EndsWith(".png")).Take(15)).ToList();
            var crops = new List<Mat>();
            foreach (var f in files)
            {
                using var g = Cv2.ImRead(Path.Combine(Paths.Root, f), ImreadModes.Grayscale);
                foreach (var w in new[] { 200, 400, 700 })
                {
                    if (w > g.Width || w * 3 / 4 > g.Height) continue;
                    double k = (double)SW / w;
                    using var lv = new Mat();
                    Cv2.Resize(g, lv, new Size(Math.Max(SW, (int)Math.Round(g.Width * k)), Math.Max(SH, (int)Math.Round(g.Height * k))), 0, 0, InterpolationFlags.Area);
                    for (int y = 0; y + SH <= lv.Height; y += 9)
                        for (int x = 0; x + SW <= lv.Width; x += 11)
                            crops.Add(new Mat(lv, new Rect(x, y, SW, SH)).Clone());
                }
            }
            int bad = Outline.FastSelfTest(crops);
            Console.WriteLine($"fast vs OpenCV masks: {crops.Count:N0} crops, {bad} differ");
            var mb = new byte[Outline.MD];
            var sw0 = Stopwatch.StartNew();
            unsafe { foreach (var c in crops.Take(5000)) Outline.MakeMaskFast((byte*)c.DataPointer, (int)c.Step(), mb); }
            Console.WriteLine($"fast single thread: {sw0.Elapsed.TotalMilliseconds * 1000 / Math.Min(5000, crops.Count):F0} us");
            sw0.Restart();
            unsafe { Parallel.For(0, crops.Count, i => { var m = new byte[Outline.MD]; Outline.MakeMaskFast((byte*)crops[i].DataPointer, (int)crops[i].Step(), m); }); }
            Console.WriteLine($"fast 20 threads: {sw0.Elapsed.TotalMilliseconds * 1000 / crops.Count * Environment.ProcessorCount:F0} us thread-time each");
            return;
        }
        var done = File.Exists(Paths.Tiles) ? new HashSet<string>(File.ReadAllLines(Paths.Tiles)) : new();
        var todo = ReadManifest().Where(f => !done.Contains(f)).ToList();
        foreach (var big in new[] { false, true })
        {
            var pick = todo.Where(f => (f.EndsWith(".png", StringComparison.OrdinalIgnoreCase) && big) ||
                                       (!f.EndsWith(".png", StringComparison.OrdinalIgnoreCase) && !big))
                           .Take(n).ToList();
            if (pick.Count == 0) continue;
            if (Environment.GetEnvironmentVariable("NOCOMPARE") == null) Compare(pick.Take(20).ToList());
            var sw = Stopwatch.StartNew();
            long crops = 0;
            Parallel.For(0, pick.Count, i =>
            {
                var r = ProcessTile(Path.Combine(Paths.Root, pick[i]));
                Interlocked.Add(ref crops, r.Item1.Count);
            });
            Console.WriteLine($"{(big ? "PNG (mostly 1024 px)" : "JPG (343 px)")}: {pick.Count} tiles in " +
                              $"{sw.Elapsed.TotalSeconds:F1}s = {pick.Count / sw.Elapsed.TotalSeconds:F0} tiles/s, {crops:N0} crops");
        }
    }

    static IEnumerable<string> ReadManifest()
    {
        // The downloader may be writing this file right now.
        using var fs = new FileStream(Paths.Manifest, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        using var r = new StreamReader(fs);
        string? line;
        var files = new List<string>();
        while ((line = r.ReadLine()) != null)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            try
            {
                using var doc = JsonDocument.Parse(line);
                if (doc.RootElement.TryGetProperty("file", out var f) && f.GetString() is { } s)
                    files.Add(s.Replace('/', '\\'));
            }
            catch (JsonException) { /* half-written last line */ }
        }
        return files;
    }

    /// <summary>Trim crops written for tiles that were never committed to tiles.txt.</summary>
    static void RepairTail(int tileCount)
    {
        if (!File.Exists(Paths.Meta)) { File.Delete(Paths.Feats); File.Delete(Paths.Masks); return; }
        if (!File.Exists(Paths.Masks) && new FileInfo(Paths.Meta).Length > 0)
            throw new Exception("This index was built before outline masks existed. " +
                                $"Delete {Paths.Index} and run index again.");
        int size = Marshal.SizeOf<CropMeta>();
        var bytes = File.ReadAllBytes(Paths.Meta);
        long n = Math.Min(bytes.Length / size, new FileInfo(Paths.Feats).Length / Features.D);
        n = Math.Min(n, new FileInfo(Paths.Masks).Length / Outline.MaskBytes);
        var metas = MemoryMarshal.Cast<byte, CropMeta>(bytes.AsSpan(0, (int)(n * size)));
        while (n > 0 && metas[(int)n - 1].Tile >= tileCount) n--;
        using (var m = new FileStream(Paths.Meta, FileMode.Open)) m.SetLength(n * size);
        using (var f = new FileStream(Paths.Feats, FileMode.Open)) f.SetLength(n * Features.D);
        using (var k = new FileStream(Paths.Masks, FileMode.Open)) k.SetLength(n * Outline.MaskBytes);
    }

    static unsafe (List<CropMeta>, List<sbyte[]>, List<byte[]>) ProcessTile(string path)
    {
        var metas = new List<CropMeta>();
        var feats = new List<sbyte[]>();
        var masks = new List<byte[]>();
        using var img = Cv2.ImRead(path, ImreadModes.Color);
        if (img.Empty()) return (metas, feats, masks);
        var maskBuf = new byte[Outline.MD];

        using var tmp = new Mat();
        bool large = Math.Min(img.Width, img.Height) >= LargeImage;
        var scales = large ? ScalesLarge : ScalesSmall;
        int strideDiv = large ? StrideDivLarge : StrideDivSmall;
        int uniformKept = 0;

        // Grey and "empty pixel" images once; each rotation/mirror transforms these.
        using var gray0 = img.CvtColor(ColorConversionCodes.BGR2GRAY);
        using var empty0 = new Mat();
        {
            var ch = img.Split();
            using var maxc = new Mat();
            Cv2.Max(ch[0], ch[1], maxc);
            Cv2.Max(maxc, ch[2], maxc);
            foreach (var c in ch) c.Dispose();
            Cv2.Threshold(maxc, empty0, NodataLevel, 1, ThresholdTypes.BinaryInv);
        }

        // Pyramid: one shrunken copy per crop size, in which every crop of that size
        // is exactly SW x SH. Built once per tile; the rotations are cheap on these.
        int side = Math.Min(img.Width, img.Height);
        var levels = new Mat?[scales.Length];
        for (int k = 0; k < scales.Length; k++)
        {
            int w = (int)Math.Round(scales[k] * side);
            double f = (double)SW / w;
            levels[k] = new Mat();
            Cv2.Resize(gray0, levels[k]!, new Size(Math.Max(SW, (int)Math.Round(img.Width * f)),
                                                  Math.Max(SH, (int)Math.Round(img.Height * f))),
                       0, 0, InterpolationFlags.Area);
        }
        try
        {
            for (int t = 0; t < 8; t++)
            {
                // Integral image of empty pixels for fast per-crop nodata counts (full resolution).
                using var empty = Features.Transform(empty0, t);
                using var integ = new Mat();
                Cv2.Integral(empty, integ, MatType.CV_32S);
                int vw = empty.Width, vh = empty.Height;

                for (int k = 0; k < scales.Length; k++)
                {
                    int w = (int)Math.Round(scales[k] * side);
                    int h = w * 3 / 4;
                    if (w > vw || h > vh) continue;
                    int stride = Math.Max(1, w / strideDiv);
                    double f = (double)SW / w;
                    using var level = Features.Transform(levels[k]!, t);
                    foreach (int y in Positions(vh - h, stride))
                        foreach (int x in Positions(vw - w, stride))
                        {
                            int emptyPx = integ.At<int>(y + h, x + w) - integ.At<int>(y, x + w)
                                        - integ.At<int>(y + h, x) + integ.At<int>(y, x);
                            if (emptyPx > MaxNodata * w * h) continue;

                            // Coordinates stay in full-resolution transformed pixels (the
                            // renderer cuts from those); features and mask come from the level.
                            int xs = Math.Min((int)Math.Round(x * f), level.Width - SW);
                            int ys = Math.Min((int)Math.Round(y * f), level.Height - SH);
                            using var roi = new Mat(level, new Rect(xs, ys, SW, SH));
                            var q = new sbyte[Features.D];
                            var (mean, std, scale) = Features.Compute(roi, q, tmp);
                            if (std < Features.ContrastFloor)
                            {
                                if (std >= UniformStd || uniformKept >= MaxUniformPerTile) continue;
                                uniformKept++;
                            }
                            metas.Add(new CropMeta
                            {
                                Transform = (byte)t, X = (ushort)x, Y = (ushort)y, W = (ushort)w,
                                Mean = mean, Std = std, Scale = scale,
                            });
                            feats.Add(q);

                            // Two-tone shape for outline matching (uniform crops have none).
                            var packed = new byte[Outline.MaskBytes];
                            if (std >= Features.ContrastFloor)
                            {
                                Outline.MakeMaskFast((byte*)roi.DataPointer, (int)roi.Step(), maskBuf);
                                Outline.Pack(maskBuf, packed);
                            }
                            masks.Add(packed);
                        }
                }
            }
        }
        finally { foreach (var l in levels) l?.Dispose(); }
        return (metas, feats, masks);
    }

    static (List<CropMeta>, List<sbyte[]>, List<byte[]>) ProcessTileOld(string path)
    {
        var metas = new List<CropMeta>();
        var feats = new List<sbyte[]>();
        var masks = new List<byte[]>();
        using var img = Cv2.ImRead(path, ImreadModes.Color);
        if (img.Empty()) return (metas, feats, masks);
        var maskBuf = new byte[Outline.MD];

        using var tmp = new Mat();
        bool large = Math.Min(img.Width, img.Height) >= LargeImage;
        var scales = large ? ScalesLarge : ScalesSmall;
        int strideDiv = large ? StrideDivLarge : StrideDivSmall;
        int uniformKept = 0;
        for (int t = 0; t < 8; t++)
        {
            using var v = Features.Transform(img, t);
            using var gray = v.CvtColor(ColorConversionCodes.BGR2GRAY);

            // Integral image of "empty" pixels for fast per-crop nodata counts.
            var ch = v.Split();
            using var maxc = new Mat();
            Cv2.Max(ch[0], ch[1], maxc);
            Cv2.Max(maxc, ch[2], maxc);
            foreach (var c in ch) c.Dispose();
            using var mask = new Mat();
            Cv2.Threshold(maxc, mask, NodataLevel, 1, ThresholdTypes.BinaryInv);
            using var integ = new Mat();
            Cv2.Integral(mask, integ, MatType.CV_32S);

            int side = Math.Min(v.Width, v.Height);
            foreach (var s in scales)
            {
                int w = (int)Math.Round(s * side);
                int h = w * 3 / 4;
                if (w > v.Width || h > v.Height) continue;
                int stride = Math.Max(1, w / strideDiv);
                foreach (int y in Positions(v.Height - h, stride))
                    foreach (int x in Positions(v.Width - w, stride))
                    {
                        int empty = integ.At<int>(y + h, x + w) - integ.At<int>(y, x + w)
                                  - integ.At<int>(y + h, x) + integ.At<int>(y, x);
                        if (empty > MaxNodata * w * h) continue;

                        var q = new sbyte[Features.D];
                        using var roi = new Mat(gray, new Rect(x, y, w, h));
                        var (mean, std, scale) = Features.Compute(roi, q, tmp);
                        if (std < Features.ContrastFloor)
                        {
                            if (std >= UniformStd || uniformKept >= MaxUniformPerTile) continue;
                            uniformKept++;
                        }
                        metas.Add(new CropMeta
                        {
                            Transform = (byte)t, X = (ushort)x, Y = (ushort)y, W = (ushort)w,
                            Mean = mean, Std = std, Scale = scale,
                        });
                        feats.Add(q);

                        // Two-tone shape for outline matching (uniform crops have none).
                        var packed = new byte[Outline.MaskBytes];
                        if (std >= Features.ContrastFloor)
                        {
                            Outline.MakeMask(roi, otsu: true, maskBuf);
                            Outline.Pack(maskBuf, packed);
                        }
                        masks.Add(packed);
                    }
            }
        }
        return (metas, feats, masks);
    }

    /// <summary>0, stride, 2*stride, ... and the far edge if it isn't nearly covered.</summary>
    static IEnumerable<int> Positions(int max, int stride)
    {
        int last = 0;
        for (int p = 0; p <= max; p += stride) { yield return p; last = p; }
        if (max - last > stride / 2) yield return max;
    }
}
