using TorchSharp;
using static TorchSharp.torch;

/// <summary>
/// Matching on the NVIDIA GPU with TorchSharp (PyTorch's engine). The frames
/// sit on the GPU as one half-precision matrix; each chunk of crops is copied
/// over, multiplied against all frames on the tensor cores (cuBLAS), and the
/// best K per frame are merged into a running top-K, all on the GPU.
///
/// The frame matrix is pre-scaled so that a dot product is directly
/// "matching score minus a constant", in percent (a range of about -100..100),
/// which half precision holds to about 0.05 points.
/// </summary>
sealed class GpuScorer : IDisposable
{
    readonly Device dev;
    readonly Tensor frames;       // [nF, dim] float16
    Tensor? bestScore;            // [nF, K] float32
    Tensor? bestId;               // [nF, K] int64
    readonly int k;

    public static bool Available()
    {
        try { return cuda.is_available(); }
        catch (Exception e)
        {
            Console.WriteLine($"GPU not usable ({e.GetType().Name}: {e.Message}); matching on the CPU.");
            return false;
        }
    }

    public static string DeviceName() => "CUDA GPU";

    /// <param name="frameVectors">[nF * dim] floats, already in percent units.</param>
    public GpuScorer(float[] frameVectors, int nF, int dim, int k)
    {
        dev = CUDA;
        this.k = k;
        using var cpu = tensor(frameVectors, new long[] { nF, dim });
        frames = cpu.to(ScalarType.Float16, dev);
    }

    /// <summary>Scores one chunk of crops. valid[i] = false leaves crop i out.</summary>
    public static double TUp, TMul, TTop;
    public void Add(short[] crops, int n, int dim, bool[] valid, int firstId)
    {
        using var scope = NewDisposeScope();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        // Upload the raw int16 values (one copy of the whole buffer, no CPU-side
        // conversion), then convert to half precision on the GPU.
        var c = tensor(crops, new long[] { crops.Length / dim, dim }).to(dev);
        if (n < c.shape[0]) c = c.narrow(0, 0, n);
        c = c.to(ScalarType.Float16);
        if (Prof) { cuda.synchronize(); TUp += sw.Elapsed.TotalSeconds; sw.Restart(); }
        // The product is already half precision (cuBLAS fp16 output), so top-K runs
        // on it directly; converting the whole [nF, n] matrix to fp32 first only cost time.
        var s = matmul(frames, c.t());                                    // [nF, n] float16
        if (Prof) { cuda.synchronize(); TMul += sw.Elapsed.TotalSeconds; sw.Restart(); }
        var mask = tensor(valid).to(dev).narrow(0, 0, n).logical_not();
        s = s.masked_fill(mask.unsqueeze(0), float.NegativeInfinity);
        int kk = Math.Min(k, n);
        var (v16, i) = s.topk(kk, dim: 1);
        var v = v16.to(ScalarType.Float32);
        i = i + firstId;
        if (bestScore is null)
        {
            bestScore = v.DetachFromDisposeScope();
            bestId = i.DetachFromDisposeScope();
            return;
        }
        var allV = cat(new[] { bestScore, v }, 1);
        var allI = cat(new[] { bestId!, i }, 1);
        var (tv, ti) = allV.topk(Math.Min(k, (int)allV.shape[1]), dim: 1);
        var newId = allI.gather(1, ti);
        bestScore.Dispose(); bestId!.Dispose();
        bestScore = tv.DetachFromDisposeScope();
        bestId = newId.DetachFromDisposeScope();
        if (Prof) { cuda.synchronize(); TTop += sw.Elapsed.TotalSeconds; }
    }
    public static readonly bool Prof = Environment.GetEnvironmentVariable("GPUPROF") != null;

    /// <summary>Copies the top-K back: scores (percent minus the constant) and crop ids, -1 where empty.</summary>
    public (float[] score, long[] id) Result(int nF)
    {
        var scores = new float[nF * k];
        var ids = new long[nF * k];
        Array.Fill(scores, float.NegativeInfinity);
        Array.Fill(ids, -1);
        if (bestScore is null) return (scores, ids);
        int kk = (int)bestScore.shape[1];
        var v = bestScore.cpu().data<float>().ToArray();
        var i = bestId!.cpu().data<long>().ToArray();
        for (int f = 0; f < nF; f++)
            for (int j = 0; j < kk; j++)
            {
                if (float.IsNegativeInfinity(v[f * kk + j])) continue;
                scores[f * k + j] = v[f * kk + j];
                ids[f * k + j] = i[f * kk + j];
            }
        return (scores, ids);
    }

    public void Dispose()
    {
        frames.Dispose();
        bestScore?.Dispose();
        bestId?.Dispose();
    }
}
