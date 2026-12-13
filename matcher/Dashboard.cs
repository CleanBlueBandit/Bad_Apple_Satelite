using System.Globalization;
using System.Text.Json;
using OpenCvSharp;

/// <summary>
/// The 1920x1080 dashboard layout for rendered clips:
///   top left (largest): Bad Apple frame | matched satellite crop
///   under it: the match score on a -1..1 scale, and a bar per score part
///   right: a world map (made from the downloaded tiles themselves) with every
///   place the video visits as a faint dot and the current one highlighted,
///   where the crop was taken, and the match score over the whole video.
/// </summary>
static partial class Preview
{
    // ---------------- tile locations ----------------

    sealed record TileInfo(double MinLon, double MinLat, double MaxLon, double MaxLat, string Source, string Date, double Cloud);

    static Dictionary<string, TileInfo>? tileInfos;

    static string NormTile(string p) => p.Replace('/', '\\');

    /// <summary>Location box, source and date of every downloaded tile, from the manifest.</summary>
    static Dictionary<string, TileInfo> TileInfos()
    {
        if (tileInfos != null) return tileInfos;
        var res = new Dictionary<string, TileInfo>(StringComparer.OrdinalIgnoreCase);
        using var fs = new FileStream(Paths.Manifest, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        using var r = new StreamReader(fs);
        string? line;
        while ((line = r.ReadLine()) != null)
        {
            try
            {
                using var d = JsonDocument.Parse(line);
                var e = d.RootElement;
                if (!e.TryGetProperty("file", out var f) || !e.TryGetProperty("bbox", out var b) || b.ValueKind != JsonValueKind.Array) continue;
                var bb = b.EnumerateArray().Select(x => x.GetDouble()).ToArray();
                if (bb.Length < 4) continue;
                string src = e.TryGetProperty("source", out var s) ? s.GetString() ?? "" : "copernicus";
                string date = e.TryGetProperty("datetime", out var dt) ? (dt.GetString() ?? "")[..Math.Min(10, (dt.GetString() ?? "").Length)] : "";
                double cloud = e.TryGetProperty("cloud_cover", out var c) && c.ValueKind == JsonValueKind.Number ? c.GetDouble() : 50;
                res[NormTile(f.GetString()!)] = new TileInfo(bb[0], bb[1], bb[2], bb[3], src, date, cloud);
            }
            catch (JsonException) { }
        }
        return tileInfos = res;
    }

    static string SourceName(string s) => s switch
    {
        "planetary-landsat" => "Landsat 8/9",
        _ => "Sentinel-2",
    };

    /// <summary>
    /// Where the centre of a crop is on Earth: the crop's centre is taken back
    /// through the rotation/mirror to the original image, then placed inside the
    /// tile's longitude/latitude box. t is the transformed tile image.
    /// </summary>
    static (double lon, double lat)? CropLonLat(Match m, Mat t)
    {
        if (!TileInfos().TryGetValue(NormTile(m.Tile), out var ti)) return null;
        double Wt = t.Width, Ht = t.Height;
        var (x, y) = m.Centre;
        if (m.T >= 4) x = Wt - x;                       // undo the mirror (applied last)
        double u, v;                                    // position in the original image, 0..1
        switch (m.T & 3)
        {
            case 0: u = x / Wt; v = y / Ht; break;
            case 1: u = y / Ht; v = (Wt - x) / Wt; break;   // undo 90 degrees clockwise
            case 2: u = (Wt - x) / Wt; v = (Ht - y) / Ht; break;
            default: u = (Ht - y) / Ht; v = x / Wt; break;  // undo 90 degrees counter-clockwise
        }
        return (ti.MinLon + u * (ti.MaxLon - ti.MinLon), ti.MaxLat - v * (ti.MaxLat - ti.MinLat));
    }

    // ---------------- the world map ----------------

    const int MapMasterW = 2048, MapMasterH = 1024;

    /// <summary>
    /// A world map painted from the downloaded tiles: each tile, shrunk, at its
    /// location box, on a dark ocean, clearest tiles on top. Cached in the index
    /// folder and rebuilt when the number of tiles has grown by more than 5%.
    /// </summary>
    static Mat WorldMap()
    {
        var infos = TileInfos();
        var path = Path.Combine(Paths.Index, $"worldmap_{MapMasterW}.png");
        var countPath = path + ".count";
        if (File.Exists(path) && File.Exists(countPath) &&
            int.TryParse(File.ReadAllText(countPath), out int built) && built >= infos.Count * 0.95)
            return Cv2.ImRead(path, ImreadModes.Color);

        Console.WriteLine($"Painting the world map from {infos.Count:N0} tiles (once; cached in {Paths.Index})...");
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var map = new Mat(MapMasterH, MapMasterW, MatType.CV_8UC3, new Scalar(46, 28, 16));
        var items = infos.Where(kv => kv.Value.MaxLon - kv.Value.MinLon < 20)   // skip boxes that wrap around the date line
                         .OrderByDescending(kv => kv.Value.Cloud).ToList();
        var pieces = new (Rect r, Mat? img)[items.Count];
        int done = 0;
        Parallel.For(0, items.Count, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, i =>
        {
            var (file, ti) = (items[i].Key, items[i].Value);
            int x0 = (int)Math.Floor((ti.MinLon + 180) / 360 * MapMasterW), x1 = (int)Math.Ceiling((ti.MaxLon + 180) / 360 * MapMasterW);
            int y0 = (int)Math.Floor((90 - ti.MaxLat) / 180 * MapMasterH), y1 = (int)Math.Ceiling((90 - ti.MinLat) / 180 * MapMasterH);
            x0 = Math.Clamp(x0, 0, MapMasterW - 1); y0 = Math.Clamp(y0, 0, MapMasterH - 1);
            x1 = Math.Clamp(Math.Max(x1, x0 + 1), 1, MapMasterW); y1 = Math.Clamp(Math.Max(y1, y0 + 1), 1, MapMasterH);
            var rect = new Rect(x0, y0, x1 - x0, y1 - y0);
            Mat? small = null;
            try
            {
                using var img = Cv2.ImRead(Path.Combine(Paths.Root, file), ImreadModes.ReducedColor4);
                if (!img.Empty())
                {
                    small = new Mat();
                    Cv2.Resize(img, small, rect.Size, 0, 0, InterpolationFlags.Area);
                }
            }
            catch { small?.Dispose(); small = null; }
            pieces[i] = (rect, small);
            int n = Interlocked.Increment(ref done);
            if (n % 10000 == 0) Console.WriteLine($"  {n:N0}/{items.Count:N0} tiles");
        });
        foreach (var (rect, img) in pieces)
        {
            if (img == null) continue;
            // Leave black "no data" swath edges out, so they don't paint over neighbours.
            using var gray = img.CvtColor(ColorConversionCodes.BGR2GRAY);
            using var mask = gray.Threshold(10, 255, ThresholdTypes.Binary);
            using (var dst = new Mat(map, rect)) img.CopyTo(dst, mask);
            img.Dispose();
        }
        Cv2.ImWrite(path, map);
        File.WriteAllText(countPath, infos.Count.ToString(CultureInfo.InvariantCulture));
        Console.WriteLine($"World map done in {sw.Elapsed.TotalSeconds:F0}s.");
        return map;
    }

    // ---------------- the dashboard ----------------

    sealed class Dashboard
    {
        public static readonly Size Size = new(1920, 1080);
        // Layout: the two 720x540 panels top left; the map, location and big score in
        // the right column; the part bars under the panels; the score timeline along the bottom.
        static readonly Rect FramePanel = new(24, 24, 720, 540), CropPanel = new(760, 24, 720, 540);
        static readonly Rect MapRect = new(1504, 24, 392, 196);
        static readonly Rect Timeline = new(24, 880, 1840, 156);
        const int BarsX = 24, WeightX = 300, BarsY = 626, RowH = 44, BarL = 390, BarR = 1370;
        const int ScoreX = 1504, ScoreY = 400;

        static readonly Scalar Bg = new(20, 20, 20), Panel = new(34, 34, 34), Text = new(235, 235, 235),
            Dim = new(130, 130, 130), Faint = new(80, 80, 80), Good = new(120, 220, 120), Bad = new(90, 90, 235),
            Accent = new(40, 200, 255);

        static readonly string[] Labels = { "brightness pattern", "edges", "tone", "shape", "contrast" };

        readonly Mat background;
        readonly Dictionary<int, Match> shown;
        readonly double fps;
        readonly int total;
        readonly float[] weights;

        public Dashboard(Dictionary<int, Match> shown, double fps, int total)
        {
            this.shown = shown; this.fps = fps; this.total = total;
            var method = shown.Values.FirstOrDefault(m => !m.Flat)?.Method ?? "";
            weights = (Weights.Parse(method) ?? new Weights(1, 1, 0)).ToArray();
            background = BuildBackground();
        }

        static float Signed(float pct) => pct / 50f - 1f;   // 0..100 % -> -1..1

        static void Put(Mat img, string s, int x, int y, double scale, Scalar c, int thick = 1, HersheyFonts font = HersheyFonts.HersheySimplex) =>
            Cv2.PutText(img, s, new Point(x, y), font, scale, c, thick, LineTypes.AntiAlias);

        static Point MapPoint(double lon, double lat) =>
            new(MapRect.X + (int)Math.Round((lon + 180) / 360 * MapRect.Width),
                MapRect.Y + (int)Math.Round((90 - lat) / 180 * MapRect.Height));

        Mat BuildBackground()
        {
            var bg = new Mat(Size, MatType.CV_8UC3, Bg);
            bg[FramePanel].SetTo(Panel); bg[CropPanel].SetTo(Panel);

            // World map, graticule, and every place the video visits as a faint dot.
            using (var master = WorldMap())
            using (var dst = new Mat(bg, MapRect))
                Cv2.Resize(master, dst, MapRect.Size, 0, 0, InterpolationFlags.Area);
            for (int lon = -150; lon <= 150; lon += 30)
            {
                var a = MapPoint(lon, 90); var b = MapPoint(lon, -90);
                Cv2.Line(bg, a, b, new Scalar(70, 60, 50), 1, LineTypes.AntiAlias);
            }
            for (int lat = -60; lat <= 60; lat += 30)
                Cv2.Line(bg, MapPoint(-180, lat), MapPoint(180, lat), new Scalar(70, 60, 50), 1, LineTypes.AntiAlias);
            Cv2.Rectangle(bg, MapRect, Faint, 1);
            var infos = TileInfos();
            foreach (var t in shown.Values.Where(m => !m.Flat).Select(m => NormTile(m.Tile)).Distinct())
                if (infos.TryGetValue(t, out var ti))
                {
                    var p = MapPoint((ti.MinLon + ti.MaxLon) / 2, (ti.MinLat + ti.MaxLat) / 2);
                    Cv2.Rectangle(bg, new Rect(p.X, p.Y, 1, 1), new Scalar(235, 235, 235), -1);
                }
            Put(bg, "WHERE THE CROP WAS TAKEN", MapRect.X, MapRect.Bottom + 30, 0.55, Dim);

            // Match score over the whole video (the shown match of every frame).
            Put(bg, "MATCH SCORE OVER THE VIDEO", Timeline.X, Timeline.Y - 12, 0.55, Dim);
            bg[Timeline].SetTo(Panel);
            // Scores are almost never negative, so the timeline runs from 0 (bottom) to +1 (top).
            int y0 = Timeline.Bottom - 6, y1 = Timeline.Y + 6;
            int Y(float v) => y0 - (int)(Math.Clamp(v, 0, 1) * (y0 - y1));
            foreach (var g in new[] { 0.25f, 0.5f, 0.75f })
                Cv2.Line(bg, new Point(Timeline.X, Y(g)), new Point(Timeline.Right - 1, Y(g)), new Scalar(44, 44, 44), 1);
            Point? prev = null;
            for (int px = 0; px < Timeline.Width; px++)
            {
                int f = (int)((long)px * total / Timeline.Width);
                if (!shown.TryGetValue(f, out var m)) { prev = null; continue; }
                var p = new Point(Timeline.X + px, Y(Signed(m.Score)));
                if (prev is Point q) Cv2.Line(bg, q, p, m.Flat ? Dim : Accent, 1, LineTypes.AntiAlias);
                prev = p;
            }
            Put(bg, "+1", Timeline.Right + 6, y1 + 5, 0.4, Dim);
            Put(bg, "+.5", Timeline.Right + 4, Y(0.5f) + 5, 0.4, Dim);
            Put(bg, " 0", Timeline.Right + 6, y0 + 5, 0.4, Dim);

            // Score parts: names, weights, the -1..1 axis.
            Put(bg, "MATCH SCORE", ScoreX, ScoreY, 0.6, Dim);
            Put(bg, "PART", BarsX, BarsY - 22, 0.5, Dim);
            Put(bg, "WEIGHT", WeightX, BarsY - 22, 0.5, Dim);
            Put(bg, "-1", BarL + 2, BarsY - 22, 0.45, Dim);
            Put(bg, "0", (BarL + BarR) / 2 - 4, BarsY - 22, 0.45, Dim);
            Put(bg, "+1", BarR - 12, BarsY - 22, 0.45, Dim);
            for (int i = 0; i < Labels.Length; i++)
            {
                int y = BarsY + i * RowH;
                var c = weights[i] != 0 ? Text : Faint;
                Put(bg, Labels[i], BarsX, y + 26, 0.6, c);
                Put(bg, weights[i] == 0 ? "-" : weights[i].ToString("0.##", CultureInfo.InvariantCulture), WeightX + 8, y + 26, 0.6, c);
                Cv2.Rectangle(bg, new Rect(BarL, y + 10, BarR - BarL, 22), Panel, -1);
                Cv2.Line(bg, new Point((BarL + BarR) / 2, y + 6), new Point((BarL + BarR) / 2, y + 36), Faint, 1);
            }
            return bg;
        }

        /// <summary>"12.34° N" (Hershey fonts have no degree sign, so it's drawn); returns the end x.</summary>
        static int PutDegrees(Mat img, double value, string hemi, int x, int y)
        {
            var num = value.ToString("0.00", CultureInfo.InvariantCulture);
            var size = Cv2.GetTextSize(num, HersheyFonts.HersheySimplex, 0.9, 2, out _);
            Put(img, num, x, y, 0.9, Text, 2);
            Cv2.Circle(img, new Point(x + size.Width + 7, y - size.Height + 3), 4, Text, 2, LineTypes.AntiAlias);
            Put(img, hemi, x + size.Width + 18, y, 0.9, Text, 2);
            return x + size.Width + 18 + Cv2.GetTextSize(hemi, HersheyFonts.HersheySimplex, 0.9, 2, out _).Width;
        }

        static void Label(Mat img, Rect panel, string text)
        {
            var band = new Rect(panel.X, panel.Bottom - 34, panel.Width, 34);
            using (var roi = new Mat(img, band))
            using (var dark = new Mat(band.Size, MatType.CV_8UC3, Scalar.All(0)))
                Cv2.AddWeighted(roi, 0.45, dark, 0.55, 0, roi);
            Put(img, text, panel.X + 12, panel.Bottom - 11, 0.6, Text);
        }

        public void Compose(int f, Mat frame, Mat outFrame)
        {
            background.CopyTo(outFrame);
            using (var dst = new Mat(outFrame, FramePanel)) Cv2.Resize(frame, dst, FramePanel.Size, 0, 0, InterpolationFlags.Cubic);
            var ts = TimeSpan.FromSeconds(f / fps);
            Label(outFrame, FramePanel, $"BAD APPLE!!   frame {f}   {ts:mm\\:ss\\.ff}");

            if (!shown.TryGetValue(f, out var m))
            {
                Put(outFrame, "no match", CropPanel.X + 20, CropPanel.Y + 40, 0.8, Dim);
                return;
            }
            var key = Key(m);
            if (!cache.TryGetValue(key, out var tile)) { Prefetch(new[] { m }); tile = cache[key]; }
            using (var cut = CutShown(tile, m, CropPanel.Size))
            using (var dst = new Mat(outFrame, CropPanel))
                cut.CopyTo(dst);
            TileInfos().TryGetValue(NormTile(m.Tile), out var ti);
            Label(outFrame, CropPanel, ti == null ? "SATELLITE" : $"SATELLITE   {SourceName(ti.Source)}   {ti.Date}");

            // Big score.
            float s = Signed(m.Score);
            var sc = s >= 0 ? Good : Bad;
            Put(outFrame, s.ToString("+0.00;-0.00", CultureInfo.InvariantCulture), ScoreX - 4, ScoreY + 90, 3.0, sc, 5, HersheyFonts.HersheyDuplex);
            int bx0 = ScoreX, bx1 = MapRect.Right, by = ScoreY + 116;
            Cv2.Rectangle(outFrame, new Rect(bx0, by, bx1 - bx0, 16), Panel, -1);
            int mid = (bx0 + bx1) / 2, end = mid + (int)(Math.Clamp(s, -1, 1) * (bx1 - bx0) / 2);
            Cv2.Rectangle(outFrame, new Rect(Math.Min(mid, end), by, Math.Abs(end - mid) + 1, 16), sc, -1);
            Cv2.Line(outFrame, new Point(mid, by - 4), new Point(mid, by + 20), Dim, 1);
            int iy = by + 60;
            Put(outFrame, $"frame {f} of {total}", ScoreX, iy, 0.6, Dim);
            if (m.Frame != f) Put(outFrame, $"held from frame {m.Frame}", ScoreX, iy + 30, 0.6, Accent);
            if (m.Flat)
            {
                Put(outFrame, "plain black/white frame:", ScoreX, iy + 60, 0.55, Dim);
                Put(outFrame, "matched by brightness only", ScoreX, iy + 85, 0.55, Dim);
            }

            // Part bars.
            for (int i = 0; i < Labels.Length; i++)
            {
                int y = BarsY + i * RowH;
                float pv = m.Parts.Length > i ? m.Parts[i] : float.NaN;
                if (float.IsNaN(pv)) { Put(outFrame, "n/a", BarR + 20, y + 27, 0.6, Faint); continue; }
                float v = Math.Clamp(Signed(pv), -1, 1);
                int c0 = (BarL + BarR) / 2, c1 = c0 + (int)(v * (BarR - BarL) / 2);
                var col = weights[i] == 0 ? Faint : v >= 0 ? Good : Bad;
                Cv2.Rectangle(outFrame, new Rect(Math.Min(c0, c1), y + 10, Math.Abs(c1 - c0) + 1, 22), col, -1);
                Put(outFrame, v.ToString("+0.00;-0.00", CultureInfo.InvariantCulture), BarR + 20, y + 27, 0.65,
                    weights[i] == 0 ? Faint : Text, weights[i] == 0 ? 1 : 2);
            }

            // Where on Earth.
            if (!m.Flat && CropLonLat(m, tile) is { } ll)
            {
                var (lon, lat) = ll;
                var p = MapPoint(lon, lat);
                Cv2.Circle(outFrame, p, 13, Accent, 2, LineTypes.AntiAlias);
                Cv2.Circle(outFrame, p, 5, new Scalar(60, 60, 255), -1, LineTypes.AntiAlias);
                Cv2.Line(outFrame, new Point(p.X, MapRect.Y), new Point(p.X, MapRect.Bottom - 1), new Scalar(40, 140, 200), 1);
                Cv2.Line(outFrame, new Point(MapRect.X, p.Y), new Point(MapRect.Right - 1, p.Y), new Scalar(40, 140, 200), 1);
                int cx = PutDegrees(outFrame, Math.Abs(lat), lat >= 0 ? "N" : "S", MapRect.X, MapRect.Bottom + 68);
                PutDegrees(outFrame, Math.Abs(lon), lon >= 0 ? "E" : "W", cx + 40, MapRect.Bottom + 68);
                if (ti != null)
                    Put(outFrame, $"{SourceName(ti.Source)}, {ti.Date}", MapRect.X, MapRect.Bottom + 100, 0.6, Dim);
            }

            // Position on the timeline.
            int tx = Timeline.X + (int)((long)f * Timeline.Width / Math.Max(1, total));
            Cv2.Line(outFrame, new Point(tx, Timeline.Y), new Point(tx, Timeline.Bottom - 1), new Scalar(60, 60, 255), 2);
        }
    }
}
