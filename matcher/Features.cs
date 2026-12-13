using System.Runtime.InteropServices;
using OpenCvSharp;

/// <summary>
/// One preprocessing path for both video frames and satellite crops, so
/// their scores are comparable: greyscale -> area-resize to 32x24 ->
/// zero mean, unit length -> quantised to sbyte with a per-vector scale.
/// The dot product of two such vectors is their normalised cross-correlation.
/// </summary>
static class Features
{
    public const int W = 32, H = 24, D = W * H; // 768, a multiple of 16 for AVX2

    /// <summary>Crops flatter than this (grey std at 32x24) look grey, not black/white.</summary>
    public const float ContrastFloor = 25f;

    public static unsafe (float mean, float std, float scale) Compute(Mat gray, Span<sbyte> q, Mat tmp)
    {
        Cv2.Resize(gray, tmp, new Size(W, H), 0, 0, InterpolationFlags.Area);
        byte* p = (byte*)tmp.DataPointer;

        double sum = 0;
        for (int i = 0; i < D; i++) sum += p[i];
        float mean = (float)(sum / D);

        double ss = 0, maxAbs = 0;
        for (int i = 0; i < D; i++)
        {
            double d = p[i] - mean;
            ss += d * d;
            if (Math.Abs(d) > maxAbs) maxAbs = Math.Abs(d);
        }
        float std = (float)Math.Sqrt(ss / D);
        if (ss < 1e-6)
        {
            q.Clear();
            return (mean, std, 0f);
        }

        // u = (p - mean) / norm  is unit length; q = u / max|u| * 127
        double norm = Math.Sqrt(ss);
        double k = 127.0 / maxAbs;
        for (int i = 0; i < D; i++)
            q[i] = (sbyte)Math.Round((p[i] - mean) * k);
        float scale = (float)(maxAbs / norm / 127.0); // u ≈ q * scale
        return (mean, std, scale);
    }

    /// <summary>8 symmetries of a square image: t&3 = quarter turns clockwise, t>=4 = mirrored.</summary>
    public static Mat Transform(Mat src, int t)
    {
        var dst = new Mat();
        switch (t & 3)
        {
            case 0: src.CopyTo(dst); break;
            case 1: Cv2.Rotate(src, dst, RotateFlags.Rotate90Clockwise); break;
            case 2: Cv2.Rotate(src, dst, RotateFlags.Rotate180); break;
            case 3: Cv2.Rotate(src, dst, RotateFlags.Rotate90Counterclockwise); break;
        }
        if (t >= 4) Cv2.Flip(dst, dst, FlipMode.Y);
        return dst;
    }
}

/// <summary>Where a crop came from. The renderer re-cuts it from the tile image.</summary>
[StructLayout(LayoutKind.Sequential, Pack = 1)]
struct CropMeta
{
    public int Tile;
    public byte Transform;
    public byte Pad;
    public ushort X, Y, W;   // in the transformed tile; height = W * 3 / 4
    public float Mean, Std;  // grey level at 32x24, before normalising (0-255)
    public float Scale;      // dequantisation factor for the feature vector

    public readonly int Hgt => W * 3 / 4;
}

static class Paths
{
    public static string Root = FindRoot();
    public static string Tiles => Path.Combine(Root, "satellite_tiles");
    public static string Manifest => Path.Combine(Tiles, "manifest.jsonl");
    /// <summary>Set with --video; otherwise the newest video file in the project folder.</summary>
    public static string? VideoOverride;
    public static string Video => VideoOverride ?? FindVideo();
    public static string Index => Path.Combine(Root, "index");
    public static string TileList => Path.Combine(Index, "tiles.txt");
    public static string Meta => Path.Combine(Index, "meta.bin");
    public static string Feats => Path.Combine(Index, "feats.bin");
    public static string Masks => Path.Combine(Index, "masks.bin");
    public static string Output => Path.Combine(Root, "output");
    /// <summary>Working files the program reads back: matches.csv, learned_weights.txt, feedback.jsonl, tune_pool.bin.</summary>
    public static string Data => Dir(Path.Combine(Output, "data"));
    /// <summary>Things to look at: the video(s) and the contact sheets.</summary>
    public static string Results => Dir(Path.Combine(Output, "results"));
    public static string Matches => Path.Combine(Data, "matches.csv");
    static string Dir(string d) { Directory.CreateDirectory(d); return d; }

    static readonly string[] VideoExts = { ".mov", ".mp4", ".mkv", ".webm", ".avi" };

    static string FindRoot()
    {
        // The project folder is the one with the downloader script in it.
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !File.Exists(Path.Combine(dir.FullName, "download_tiles.py")))
            dir = dir.Parent;
        return dir?.FullName ?? throw new Exception("Can't find the project folder (the one with download_tiles.py)");
    }

    static string? video;
    static string FindVideo()
    {
        if (video != null) return video;
        var vids = new DirectoryInfo(Root).GetFiles()
            .Where(f => VideoExts.Contains(f.Extension.ToLowerInvariant()))
            .OrderByDescending(f => f.LastWriteTimeUtc)
            .ToList();
        if (vids.Count == 0) throw new Exception($"No video file ({string.Join(", ", VideoExts)}) in {Root}");
        video = vids[0].FullName;
        Console.WriteLine($"Video: {vids[0].Name}" + (vids.Count > 1 ? " (newest of several; pick another with --video)" : ""));
        return video;
    }
}
