/// <summary>
/// Contrast-aware edge score (replaces the old outline fit and clutter parts).
///
/// Both frames and crops use their stored 32x24 grey pattern, turned back into
/// real grey levels (the index keeps each crop's std, so faint crops stay faint):
///   edge map = blur( min(gradient magnitude / Gsat, 1) ), minus its mean
/// A sharp coastline saturates at 1; a faint field boundary stays near 0. The
/// blur (sigma 1 px = 3% of the width) lets a slightly shifted edge still count.
///
///   edge = 50 + 50 * dot(F, C) / dot(F, F)      (F, C = the frame's and crop's maps)
///
/// 100% when the crop has exactly the frame's edges at full strength; lower for
/// faint or missing edges; pushed down by strong edges where the frame has none
/// (F is negative there). It is linear in the crop map, so it is one more block
/// of the matching dot product: the crop block is C * Unit, the frame block
/// F * weight * 50 / (dot(F, F) * Unit * weight sum).
/// </summary>
static class EdgeScore
{
    public const float Gsat = 60f;     // grey levels per pixel at which an edge counts fully
    public const float Unit = 1024f;   // crop maps stored as round(v * Unit) in int16
    const int W = Features.W, H = Features.H, D = Features.D;
    const float Sigma = 1f;
    const int R = 2;
    static readonly float[] Kern = Enumerable.Range(-R, 2 * R + 1).Select(i => MathF.Exp(-i * i / (2 * Sigma * Sigma))).ToArray();

    /// <summary>A frame with less edge energy than this has no edges to match.</summary>
    public const double MinEnergy = 1e-3;

    /// <summary>
    /// Centred edge map of a stored pattern (q = Features.Compute output) into e; tmp is scratch.
    /// Returns dot(e, e).
    /// </summary>
    public static double Map(ReadOnlySpan<sbyte> q, float scale, float std, Span<float> e, Span<float> tmp)
    {
        // q * scale is unit length; multiply by the norm (std * sqrt(D)) for real grey levels.
        float k = scale * std * MathF.Sqrt(D) / Gsat;
        for (int y = 0; y < H; y++)
        {
            int yu = Math.Max(y - 1, 0), yd = Math.Min(y + 1, H - 1);
            float dy = yd - yu;
            for (int x = 0; x < W; x++)
            {
                int xl = Math.Max(x - 1, 0), xr = Math.Min(x + 1, W - 1);
                float gx = (q[y * W + xr] - q[y * W + xl]) / (float)(xr - xl);
                float gy = (q[yd * W + x] - q[yu * W + x]) / dy;
                tmp[y * W + x] = Math.Min(MathF.Sqrt(gx * gx + gy * gy) * k, 1f);
            }
        }
        // Separable Gaussian blur, renormalised at the borders: tmp -> e (rows) -> tmp (columns).
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
            {
                float s = 0, n = 0;
                for (int i = -R; i <= R; i++)
                {
                    int xx = x + i;
                    if ((uint)xx >= W) continue;
                    s += Kern[i + R] * tmp[y * W + xx]; n += Kern[i + R];
                }
                e[y * W + x] = s / n;
            }
        float mean = 0;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
            {
                float s = 0, n = 0;
                for (int i = -R; i <= R; i++)
                {
                    int yy = y + i;
                    if ((uint)yy >= H) continue;
                    s += Kern[i + R] * e[yy * W + x]; n += Kern[i + R];
                }
                tmp[y * W + x] = s / n;
                mean += s / n;
            }
        mean /= D;
        double ss = 0;
        for (int i = 0; i < D; i++) { float v = tmp[i] - mean; e[i] = v; ss += v * (double)v; }
        return ss;
    }

    /// <summary>Frame f's centred edge map into e; returns dot(e, e).</summary>
    public static double FrameMap(Matcher.FrameSet frames, int f, Span<float> e, Span<float> tmp) =>
        Map(frames.Q.AsSpan(f * D, D), frames.Scale[f], frames.Std[f], e, tmp);

    /// <summary>dot(F, C) / dot(F, F): 1 = the frame's edges at full strength, 0 = unrelated.</summary>
    public static double Ratio(ReadOnlySpan<float> frame, double ff, ReadOnlySpan<float> crop)
    {
        double s = 0;
        for (int i = 0; i < D; i++) s += frame[i] * (double)crop[i];
        return s / ff;
    }

    public static float Percent(double ratio) => (float)Math.Clamp(50 + 50 * ratio, 0, 100);
}
