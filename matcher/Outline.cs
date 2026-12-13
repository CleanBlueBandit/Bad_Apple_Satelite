using System.Runtime.InteropServices;
using OpenCvSharp;

/// <summary>
/// Outline matching. Frames and crops are both turned into clean two-tone
/// shapes (masks); the outline is the border between the two tones. The score
/// is a two-way, capped "chamfer" closeness:
///   frame -> crop: how close each frame outline pixel is to the crop's outline
///   crop -> frame: how close each crop outline pixel is to the frame's outline
/// Both directions count equally, so a crop with outlines everywhere (texture)
/// is penalised by the second one.
///
/// It is computed as one dot product, so it reuses the AVX2 kernel:
///   frame vector = [ E_f * s_f , C_f ]      E = outline pixels (0/1)
///   crop vector  = [ C_c , E_c * s_c ]      C = closeness map = Dmax - min(distance, Dmax)
///   s = S / (number of outline pixels), which turns the sums into averages.
/// </summary>
static class Outline
{
    public const int MW = 48, MH = 36, MD = MW * MH;  // mask used for matching (1728 px)
    public const int VD = 2 * MD;                      // vector length (3456, a multiple of 16)
    public const int MaskBytes = MD / 8;               // packed mask size in the index (216 bytes)
    const int CW = 96, CH = 72;                        // cleanup happens at 2x matching resolution
    const int MinBlob = CW * CH / 100;                 // islands/holes under 1% of the area are removed

    const int Dmax = 4;          // distance cap in mask pixels (4/48 ≈ 8% of the width)
    const int CSteps = 4;        // closeness quantised in quarter-pixel steps
    const int Cmax = Dmax * CSteps;
    const int S = 8192;          // fixed total weight of a vector's outline pixels

    /// <summary>Dot product -> percentage. 100% = outlines lie exactly on each other.</summary>
    public static float ToPercent(float raw) => Math.Clamp(raw * PercentPerUnit, 0f, 100f);

    /// <summary>Percent per unit of the raw dot product.</summary>
    public const float PercentPerUnit = 100f / (2f * S * Cmax);

    /// <summary>Percent per unit of one half (fit or clutter) of the dot product.</summary>
    public const float HalfPercentPerUnit = 100f / (S * Cmax);

    static readonly Mat K3 = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(3, 3));

    /// <summary>
    /// Grey image -> clean 48x36 two-tone mask (1 = light side).
    /// Frames are already black/white, so they use a fixed threshold; satellite
    /// crops use Otsu's method, which picks the threshold that best splits the
    /// crop into a dark and a light half.
    /// </summary>
    public static unsafe void MakeMask(Mat gray, bool otsu, Span<byte> mask)
    {
        using var small = new Mat();
        Cv2.Resize(gray, small, new Size(CW, CH), 0, 0, InterpolationFlags.Area);
        using var bin = new Mat();
        if (otsu)
        {
            Cv2.GaussianBlur(small, small, new Size(5, 5), 0);
            Cv2.Threshold(small, bin, 0, 255, ThresholdTypes.Binary | ThresholdTypes.Otsu);
        }
        else
            Cv2.Threshold(small, bin, 127, 255, ThresholdTypes.Binary);

        // Smooth the shape: opening shaves thin spikes, closing fills narrow notches.
        Cv2.MorphologyEx(bin, bin, MorphTypes.Open, K3);
        Cv2.MorphologyEx(bin, bin, MorphTypes.Close, K3);
        // Remove small islands, then small holes (islands of the inverted mask).
        RemoveSmall(bin);
        Cv2.BitwiseNot(bin, bin);
        RemoveSmall(bin);
        Cv2.BitwiseNot(bin, bin);

        using var m = new Mat();
        Cv2.Resize(bin, m, new Size(MW, MH), 0, 0, InterpolationFlags.Area);
        byte* p = (byte*)m.DataPointer;
        for (int i = 0; i < MD; i++) mask[i] = (byte)(p[i] >= 128 ? 1 : 0);
    }

    // ---------------- fast path: plain C#, no allocations ----------------
    // Same steps and the same result as MakeMask (checked bit for bit by
    // FastSelfTest), but in reusable per-thread buffers: about a dozen small
    // OpenCV calls per crop allocate memory, which made 20 indexing threads
    // spend most of their time waiting on each other.

    static readonly bool[] K3Bits = ReadK3();
    static bool[] ReadK3()
    {
        var b = new bool[9];
        for (int y = 0; y < 3; y++) for (int x = 0; x < 3; x++) b[y * 3 + x] = K3.At<byte>(y, x) != 0;
        return b;
    }

    const int PW = CW + 4, PH = CH + 4;   // padded working size (2 px each side)

    sealed class Scratch
    {
        public readonly byte[] P = new byte[PW * PH], Q = new byte[PW * PH];
        public readonly int[] Row = new int[PW * PH];
        public readonly int[] Hist = new int[256];
        public readonly int[] Stack = new int[PW * PH], Label = new int[PW * PH];
        public readonly List<int> Area = new();
    }
    [ThreadStatic] static Scratch? scratch;
    static readonly int[] KOffsets = ReadKOffsets();
    static int[] ReadKOffsets()
    {
        var o = new List<int>();
        for (int y = 0; y < 3; y++) for (int x = 0; x < 3; x++) if (K3Bits[y * 3 + x]) o.Add((y - 1) * PW + (x - 1));
        return o.ToArray();
    }
    static readonly int[] N8 = { -PW - 1, -PW, -PW + 1, -1, 1, PW - 1, PW, PW + 1 };

    /// <summary>MakeMask(otsu: true) for an image that is already CW x CH grey.</summary>
    public static unsafe void MakeMaskFast(byte* src, int srcStride, Span<byte> mask)
    {
        var sc = scratch ??= new Scratch();
        fixed (byte* P = sc.P, Q = sc.Q)
        fixed (int* R = sc.Row, H = sc.Hist)
        {
            // Copy into the padded buffer with reflect-101 borders for the blur.
            for (int y = -2; y < CH + 2; y++)
            {
                byte* s = src + Reflect(y, CH) * srcStride;
                byte* d = P + (y + 2) * PW + 2;
                Buffer.MemoryCopy(s, d, CW, CW);
                d[-1] = s[1]; d[-2] = s[2]; d[CW] = s[CW - 2]; d[CW + 1] = s[CW - 3];
            }
            // 5x5 Gaussian (1 4 6 4 1)^2 / 256, rounded like OpenCV's bit-exact 8-bit path.
            for (int y = 0; y < PH; y++)
            {
                byte* r = P + y * PW + 2; int* o = R + y * PW + 2;
                for (int x = 0; x < CW; x++) o[x] = r[x - 2] + 4 * (r[x - 1] + r[x + 1]) + 6 * r[x] + r[x + 2];
            }
            // Blurred values go to Q's interior; Otsu histogram on the way.
            new Span<int>(H, 256).Clear();
            for (int y = 0; y < CH; y++)
            {
                int* c = R + (y + 2) * PW + 2; byte* d = Q + (y + 2) * PW + 2;
                for (int x = 0; x < CW; x++)
                {
                    int v = (c[x - 2 * PW] + 4 * (c[x - PW] + c[x + PW]) + 6 * c[x] + c[x + 2 * PW] + 128) >> 8;
                    d[x] = (byte)v; H[v]++;
                }
            }

            // Otsu threshold (OpenCV's getThreshVal_Otsu_8u), then binary: > t -> 255.
            const int N = CW * CH;
            double scale = 1.0 / N, mu = 0;
            for (int i = 0; i < 256; i++) mu += i * (double)H[i];
            mu *= scale;
            double mu1 = 0, q1 = 0, maxSigma = 0; int thresh = 0;
            for (int i = 0; i < 256; i++)
            {
                double pi = H[i] * scale;
                mu1 *= q1;
                q1 += pi;
                double q2 = 1.0 - q1;
                if (Math.Min(q1, q2) < FltEps || Math.Max(q1, q2) > 1.0 - FltEps) continue;
                mu1 = (mu1 + i * pi) / q1;
                double mu2 = (mu - q1 * mu1) / q2;
                double sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
                if (sigma > maxSigma) { maxSigma = sigma; thresh = i; }
            }
            for (int y = 0; y < CH; y++)
            {
                byte* d = Q + (y + 2) * PW + 2;
                for (int x = 0; x < CW; x++) d[x] = (byte)(d[x] > thresh ? 255 : 0);
            }

            // Open (erode, dilate) then close (dilate, erode) with the 3x3 ellipse;
            // pixels outside the image are ignored, as in OpenCV's default.
            Morph(Q, P, erode: true); Morph(P, Q, erode: false);
            Morph(Q, P, erode: false); Morph(P, Q, erode: true);

            RemoveSmallFast(Q, sc, 255);   // islands
            RemoveSmallFast(Q, sc, 0);     // holes

            // 2x area downsample (rounded) and >= 128: at least 2 of the 4 pixels are light.
            for (int y = 0; y < MH; y++)
            {
                byte* a = Q + (2 * y + 2) * PW + 2;
                for (int x = 0; x < MW; x++)
                {
                    int sum = a[2 * x] + a[2 * x + 1] + a[2 * x + PW] + a[2 * x + PW + 1];
                    mask[y * MW + x] = (byte)(((sum + 2) >> 2) >= 128 ? 1 : 0);
                }
            }
        }
    }

    const double FltEps = 1.1920928955078125e-07;   // C FLT_EPSILON

    static int Reflect(int i, int n) => i < 0 ? -i : i >= n ? 2 * n - 2 - i : i;

    /// <summary>3x3 erode/dilate of the interior of src into dst (padded layout), 32 pixels at a time.</summary>
    static unsafe void Morph(byte* src, byte* dst, bool erode)
    {
        // Border value that never wins: 255 for erode (min), 0 for dilate (max).
        byte border = (byte)(erode ? 255 : 0);
        for (int x = 1; x < CW + 3; x++) { src[PW + x] = border; src[(CH + 2) * PW + x] = border; }
        for (int y = 1; y < CH + 3; y++) { src[y * PW + 1] = border; src[y * PW + CW + 2] = border; }
        var k = KOffsets;
        int nk = k.Length, vn = System.Numerics.Vector<byte>.Count;
        for (int y = 0; y < CH; y++)
        {
            byte* s = src + (y + 2) * PW + 2; byte* d = dst + (y + 2) * PW + 2;
            for (int x = 0; x < CW; x += vn)   // CW (96) is a multiple of 16 and 32
            {
                var v = System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<byte>>(s + x + k[0]);
                for (int j = 1; j < nk; j++)
                {
                    var p = System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<byte>>(s + x + k[j]);
                    v = erode ? System.Numerics.Vector.Min(v, p) : System.Numerics.Vector.Max(v, p);
                }
                System.Runtime.CompilerServices.Unsafe.WriteUnaligned(d + x, v);
            }
        }
    }

    /// <summary>
    /// Components (8-connected) of pixels equal to fg smaller than MinBlob become
    /// the other value. Works on runs of fg pixels per row with union-find, which
    /// is much less work than visiting every pixel's 8 neighbours.
    /// </summary>
    static unsafe void RemoveSmallFast(byte* a, Scratch sc, byte fg)
    {
        fixed (int* rs = sc.Stack, re = sc.Label)   // run start / end (exclusive) per run
        {
            int* parent = rs + PW * PH / 2;           // second halves as parent / area
            int* area = re + PW * PH / 2;
            int nRuns = 0, prevFirst = 0, prevLast = 0;
            for (int y = 0; y < CH; y++)
            {
                byte* r = a + (y + 2) * PW + 2;
                int first = nRuns;
                int x = 0;
                while (x < CW)
                {
                    if (r[x] != fg) { x++; continue; }
                    int x0 = x;
                    while (x < CW && r[x] == fg) x++;
                    rs[nRuns] = x0; re[nRuns] = x; parent[nRuns] = nRuns; area[nRuns] = x - x0;
                    // 8-connected: touches a run in the previous row that overlaps [x0-1, x].
                    for (int j = prevFirst; j < prevLast; j++)
                    {
                        if (re[j] < x0 || rs[j] > x) continue;
                        int ra = Find(parent, nRuns), rb = Find(parent, j);
                        if (ra != rb) { if (ra < rb) (ra, rb) = (rb, ra); parent[ra] = rb; area[rb] += area[ra]; }
                    }
                    nRuns++;
                }
                prevFirst = first; prevLast = nRuns;
            }
            bool any = false;
            for (int i = 0; i < nRuns; i++) if (parent[i] == i && area[i] < MinBlob) { any = true; break; }
            if (!any) return;
            byte other = (byte)(255 - fg);
            int run = 0;
            for (int y = 0; y < CH && run < nRuns; y++)
            {
                byte* r = a + (y + 2) * PW + 2;
                // Runs were created row by row in left-to-right order; re-scan to find this row's count.
                int x = 0;
                while (x < CW)
                {
                    if (r[x] != fg) { x++; continue; }
                    int x0 = x;
                    while (x < CW && r[x] == fg) x++;
                    if (area[Find(parent, run)] < MinBlob)
                        for (int k = x0; k < x; k++) r[k] = other;
                    run++;
                }
            }
        }
    }

    static unsafe int Find(int* parent, int i)
    {
        while (parent[i] != i) { parent[i] = parent[parent[i]]; i = parent[i]; }
        return i;
    }

    /// <summary>Checks MakeMaskFast against MakeMask on many crops; returns the number that differ.</summary>
    public static unsafe int FastSelfTest(IEnumerable<Mat> crops)
    {
        int bad = 0;
        var m1 = new byte[MD]; var m2 = new byte[MD];
        foreach (var c in crops)
        {
            MakeMask(c, otsu: true, m1);
            MakeMaskFast((byte*)c.DataPointer, (int)c.Step(), m2);
            if (!m1.AsSpan().SequenceEqual(m2)) bad++;
        }
        return bad;
    }

    static unsafe void RemoveSmall(Mat bin)
    {
        using var labels = new Mat();
        using var stats = new Mat();
        using var cents = new Mat();
        int n = Cv2.ConnectedComponentsWithStats(bin, labels, stats, cents, PixelConnectivity.Connectivity8, MatType.CV_32S);
        if (n <= 1) return;
        var drop = new bool[n];
        bool any = false;
        for (int l = 1; l < n; l++)
            if (stats.At<int>(l, (int)ConnectedComponentsTypes.Area) < MinBlob) { drop[l] = true; any = true; }
        if (!any) return;
        int* lab = (int*)labels.DataPointer;
        byte* b = (byte*)bin.DataPointer;
        for (int i = 0; i < CW * CH; i++) if (drop[lab[i]]) b[i] = 0;
    }

    public static void Pack(ReadOnlySpan<byte> mask, Span<byte> packed)
    {
        packed.Clear();
        for (int i = 0; i < MD; i++) if (mask[i] != 0) packed[i >> 3] |= (byte)(1 << (i & 7));
    }

    public static void Unpack(ReadOnlySpan<byte> packed, Span<byte> mask)
    {
        for (int i = 0; i < MD; i++) mask[i] = (byte)((packed[i >> 3] >> (i & 7)) & 1);
    }

    /// <summary>
    /// Mask -> matching vector (see the class comment). frameSide picks the
    /// layout. Returns the number of outline pixels; 0 means there is no shape.
    /// </summary>
    public static unsafe int BuildVector(ReadOnlySpan<byte> mask, bool frameSide, Span<short> v)
    {
        // Outline = pixels with a 4-neighbour of the other tone (2 px thick, on both sides).
        Span<byte> edge = stackalloc byte[MD];
        int count = 0;
        for (int y = 0; y < MH; y++)
            for (int x = 0; x < MW; x++)
            {
                int i = y * MW + x;
                byte c = mask[i];
                bool e = (x > 0 && mask[i - 1] != c) || (x < MW - 1 && mask[i + 1] != c)
                      || (y > 0 && mask[i - MW] != c) || (y < MH - 1 && mask[i + MW] != c);
                edge[i] = (byte)(e ? 1 : 0);
                if (e) count++;
            }
        v.Clear();
        if (count == 0) return 0;

        // Distance from every pixel to the nearest outline pixel.
        using var src = new Mat(MH, MW, MatType.CV_8UC1);
        byte* sp = (byte*)src.DataPointer;
        for (int i = 0; i < MD; i++) sp[i] = (byte)(edge[i] != 0 ? 0 : 255);
        using var dist = new Mat();
        Cv2.DistanceTransform(src, dist, DistanceTypes.L2, DistanceTransformMasks.Mask3);
        float* dp = (float*)dist.DataPointer;

        short s = (short)Math.Max(1, Math.Round((double)S / count));
        int eOff = frameSide ? 0 : MD, cOff = frameSide ? MD : 0;
        for (int i = 0; i < MD; i++)
        {
            if (edge[i] != 0) v[eOff + i] = s;
            float d = Math.Min(dp[i], Dmax);
            v[cOff + i] = (short)Math.Round((Dmax - d) * CSteps);
        }
        return count;
    }

    /// <summary>How much of the frame has the same tone as the crop (dark on dark, light on light).</summary>
    public static float ToneAgreement(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
    {
        int same = 0;
        for (int i = 0; i < MD; i++) if (a[i] == b[i]) same++;
        return 100f * same / MD;
    }

    /// <summary>
    /// Checks the scoring with frames' own masks used as crops: a frame against
    /// its own mask should score ~100%, against a shifted copy noticeably less,
    /// and against a different frame less again.
    /// </summary>
    public static void SelfTest()
    {
        var frames = Matcher.LoadFrames();
        var picks = new List<int>();
        var fv = new short[VD];
        for (int f = 0; f < frames.Count && picks.Count < 8; f += frames.Count / 9)
            if (BuildVector(frames.Mask.AsSpan(f * MD, MD), true, fv) > 0) picks.Add(f);

        var cv = new short[VD];
        var shifted = new byte[MD];
        foreach (int f in picks)
        {
            var mask = frames.Mask.AsSpan(f * MD, MD);
            BuildVector(mask, true, fv);
            BuildVector(mask, false, cv);
            float self = ToPercent(Dot(fv, cv));
            for (int y = 0; y < MH; y++)
                for (int x = 0; x < MW; x++)
                    shifted[y * MW + x] = mask[y * MW + Math.Max(0, x - 3)];
            BuildVector(shifted, false, cv);
            float shift = ToPercent(Dot(fv, cv));
            int other = picks[(picks.IndexOf(f) + 1) % picks.Count];
            BuildVector(frames.Mask.AsSpan(other * MD, MD), false, cv);
            float diff = ToPercent(Dot(fv, cv));
            Console.WriteLine($"frame {f,5}: itself {self,5:F1}%   shifted 3 px {shift,5:F1}%   frame {other,5} {diff,5:F1}%");
        }
    }

    static float Dot(short[] a, short[] b)
    {
        long s = 0;
        for (int i = 0; i < a.Length; i++) s += a[i] * b[i];
        return s;
    }
}
