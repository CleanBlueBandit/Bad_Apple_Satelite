/// <summary>
/// Extra score parts that shift the ranking without changing what "matching
/// score" means. Each is 0-100%; their weights may be negative (a penalty).
///
///   contrast  how strong the crop's dark/light difference is           (crop only)
///
/// (brightness, busyness, smoothness and sharpness used to be extras too; they
/// were dropped as not mattering for this video.)
///
/// The scale is a fixed constant taken from 20,000 indexed crops, so the weight
/// keeps its meaning as the index grows: grey std 25..70 (5th-95th percentile 26..68).
/// </summary>
static class Extras
{
    public const int Count = 1;
    public const int Block = 16;          // slots in the vectors (multiple of 16 for the kernel)
    public const float Unit = 1024f;      // crop values stored as round(v * Unit) in int16
    public static readonly string[] Names = { "contrast" };

    /// <summary>Extras that existed before and were removed (their options and saved weights are ignored).</summary>
    public static readonly string[] Removed = { "bright", "busy", "smooth", "sharp" };

    const float StdLo = 25, StdHi = 70;

    /// <summary>Crop side: contrast 0..1.</summary>
    public static void Crop(in CropMeta m, Span<float> v) =>
        v[0] = Math.Clamp((m.Std - StdLo) / (StdHi - StdLo), 0f, 1f);

    /// <summary>The parts in percent.</summary>
    public static void Parts(ReadOnlySpan<float> c, Span<float> pct) => pct[0] = 100f * c[0];

    /// <summary>Crop vector block: [contrast, 0...] * Unit.</summary>
    public static void CropBlock(ReadOnlySpan<float> c, Span<short> dst)
    {
        dst.Slice(0, Block).Clear();
        dst[0] = (short)Math.Round(c[0] * Unit);
    }

    /// <summary>
    /// Frame vector block for weights e (contrast), so that dot(frame block, crop
    /// block) = sum(e_k * part_k) / coreSum.
    /// </summary>
    public static void FrameBlock(ReadOnlySpan<float> e, float coreSum, Span<float> dst)
    {
        dst.Slice(0, Block).Clear();
        dst[0] = e[0] * 100f / coreSum / Unit;
    }
}
