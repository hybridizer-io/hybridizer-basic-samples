using System;
using System.Diagnostics;
using System.Numerics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
#if HYBRIDIZER
using Hybridizer.Runtime.CUDAImports;
#endif

namespace HybridizerMonteCarlo;

public sealed class Kernel
{
    static uint Mix(uint x)
    {
        unchecked
        {
            x ^= x >> 16; x *= 0x7feb352du;
            x ^= x >> 15; x *= 0x846ca68bu;
            return x ^ (x >> 16);
        }
    }

    public const int Steps = 512;
    public const double Up64 = 1.0088780126085894, Down64 = 0.99120011290003818;
    public const uint Threshold = 2161720499u;

    static uint Seed(int path)
    {
        uint state = Mix((uint)path ^ 0x9e3779b9u);
        return state == 0 ? 1u : state;
    }

    static uint Step(uint state)
    {
        state ^= state << 13;
        state ^= state >> 17;
        return state ^ (state << 5);
    }

    public static double Payoff(int path)
    {
        uint state = Seed(path);
        float spot = 100.0f, sum = 0.0f;
        for (int j = 0; j < Steps; ++j)
        {
            state = Step(state);
            spot *= state < Threshold ? (float)Up64 : (float)Down64;
            sum += spot;
        }
        float cash = sum * (1.0f / Steps) - 100.0f;
        return cash > 0.0f ? cash : 0.0f;
    }

    // Independent FP64 arithmetic on identical draws, outside benchmark timing.
    public static double Payoff64(int path)
    {
        uint state = Seed(path);
        double spot = 100, sum = 0;
        for (int j = 0; j < Steps; ++j)
        {
            state = Step(state);
            spot *= state < Threshold ? Up64 : Down64;
            sum += spot;
        }
        return Math.Max(0, sum / Steps - 100);
    }

    public static void Lane(int paths, int stride, int lane, double[] sums, double[] squares)
    {
        double s = 0.0, q = 0.0;
        for (int i = lane; i < paths; i += stride)
        {
            double v = Payoff(i);
            s += v;
            q += v * v;
        }
        sums[lane] = s;
        squares[lane] = q;
    }

#if HYBRIDIZER
    [EntryPoint]
    public static void Price(int paths, [Out] double[] sums, [Out] double[] squares)
    {
        Lane(paths, gridDim.x * blockDim.x, blockIdx.x * blockDim.x + threadIdx.x, sums, squares);
    }
#endif
}

internal static class Program
{
    [DllImport("mcnative", CallingConvention = CallingConvention.Cdecl)]
    static extern int mc_create(int blocks, int threads, out IntPtr state);
    [DllImport("mcnative", CallingConvention = CallingConvention.Cdecl)]
    static extern int mc_run(IntPtr state, int paths, [Out] double[] sums, [Out] double[] squares, IntPtr kernelMs);
    [DllImport("mcnative", CallingConvention = CallingConvention.Cdecl)]
    static extern int mc_destroy(IntPtr state);

    [DllImport("mctrace", CallingConvention = CallingConvention.Cdecl)]
    static extern int mc_trace_start();
    [DllImport("mctrace", CallingConvention = CallingConvention.Cdecl)]
    static extern int mc_trace_stop();



    static (double price, double stderr) Result(double[] sums, double[] squares, int paths)
    {
        double sum = 0, sq = 0;
        for (int i = 0; i < sums.Length; ++i) { sum += sums[i]; sq += squares[i]; }
        double mean = sum / paths;
        double variance = Math.Max(0.0, (sq - sum * mean) / (paths - 1));
        double discount = Math.Exp(-0.05);
        return (discount * mean, discount * Math.Sqrt(variance / paths));
    }

    static void Check(int status, string where)
    {
        if (status != 0) throw new InvalidOperationException($"{where}: CUDA error {status}");
    }

    static int Run(string[] args)
    {
        string mode = args.Length > 0 ? args[0] : "cpu";
        if (mode == "verify")
        {
            const int count = 262144;
            double single = 0.0, reference = 0.0, largest = 0.0;
            for (int i = 0; i < count; ++i)
            {
                double f = Kernel.Payoff(i), d = Kernel.Payoff64(i);
                single += f; reference += d;
                largest = Math.Max(largest, Math.Abs(f-d));
            }
            double discount = Math.Exp(-0.05)/count;
            single *= discount; reference *= discount;
            Console.WriteLine(FormattableString.Invariant($"verify_paths={count},fp32_price={single:R},fp64_price={reference:R},price_abs_error={Math.Abs(single-reference):R},max_payoff_error={largest:R}"));
            return Math.Abs(single-reference) < 0.001 && largest < 0.006 ? 0 : 1;
        }
        if (mode != "cpu" && mode != "native" && mode != "hybridizer")
            throw new ArgumentException("Mode: cpu | hybridizer | native.");
        int paths = args.Length > 1 ? int.Parse(args[1]) : 1_048_576;
        int blocks = args.Length > 2 ? int.Parse(args[2]) : 112;
        int threads = args.Length > 3 ? int.Parse(args[3]) : 256;
        int repeats = args.Length > 4 ? int.Parse(args[4]) : 11;
        int warmup = args.Length > 5 ? int.Parse(args[5]) : 3;
        if (args.Length > 6 || paths < 2 || paths > 1_300_000_000 || blocks < 1 || blocks > 4096 ||
            threads < 1 || threads > 1024 || repeats < 1 || warmup < 1)
            throw new ArgumentException("Usage: <mode> [paths blocks threads repetitions warmup]; all positive (paths >= 2).");
        int lanes = blocks * threads;
        bool scalarCpu = Environment.GetEnvironmentVariable("MC_CPU_SCALAR") == "1"
            || !Vector.IsHardwareAccelerated;
        var sums = new double[lanes];
        var squares = new double[lanes];
        IntPtr state = IntPtr.Zero;
#if HYBRIDIZER
        dynamic? wrapped = null;
#endif
        try
        {
            switch (mode)
            {
                case "native":
                    Check(mc_create(blocks, threads, out state), "mc_create");
                    break;
                case "hybridizer":
#if HYBRIDIZER
                    string assembly = typeof(Kernel).Assembly.GetName().Name!;
                    string satellite = Environment.GetEnvironmentVariable("HYB_CUDA_SATELLITE")
                        ?? System.IO.Path.Combine(AppContext.BaseDirectory, assembly + "_CUDA.dll");
                    if (!System.IO.File.Exists(satellite)) throw new System.IO.FileNotFoundException("Hybridizer CUDA satellite not found.", satellite);
                    wrapped = HybRunner.Cuda(satellite).SetDistrib(blocks, 1, threads, 1, 1, 0).Wrap(new Kernel());
                    break;
#else
                    throw new InvalidOperationException("Build with -p:EnableHybridizer=true to run the Hybridizer variant.");
#endif
            }

            void Execute()
            {
                switch (mode)
                {
                    case "cpu":
                        if (scalarCpu)
                            Parallel.For(0, lanes, i => Kernel.Lane(paths, lanes, i, sums, squares));
                        else
                            Parallel.For(0, (lanes+Vector<uint>.Count-1)/Vector<uint>.Count,
                                i => CpuSimd.Lanes(paths, lanes, i*Vector<uint>.Count, sums, squares));
                        break;
                    case "native":
                        Check(mc_run(state, paths, sums, squares, IntPtr.Zero), "mc_run");
                        break;
#if HYBRIDIZER
                    case "hybridizer":
                        wrapped!.Price(paths, sums, squares);
                        Check((int)cuda.GetLastError(), "cuda.GetLastError");
                        Check((int)cuda.DeviceSynchronize(), "cuda.DeviceSynchronize");
                        break;
#endif
                }
            }

            // Fail on unwritten lanes rather than accepting zero-initialized arrays.
            Array.Fill(sums, double.NaN); Array.Fill(squares, double.NaN);
            for (int i = 0; i < warmup; ++i) Execute();
            Console.WriteLine("mode,paths,blocks,threads,rep,call_ms,end_to_end_ms,price,stderr");
            for (int i = 1; i <= repeats; ++i)
            {
                long t0 = Stopwatch.GetTimestamp();
                Execute();
                long t1 = Stopwatch.GetTimestamp();
                var (price, stderr) = Result(sums, squares, paths);
                double e2e = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                if (!double.IsFinite(price) || !double.IsFinite(stderr) || !(price > 0.0 && price < 100.0) || !(stderr > 0.0))
                    throw new InvalidOperationException($"Invalid benchmark result: {price:R} ± {stderr:R}.");
                Console.WriteLine(FormattableString.Invariant(
                    $"{mode},{paths},{blocks},{threads},{i},{Stopwatch.GetElapsedTime(t0,t1).TotalMilliseconds:R},{e2e:R},{price:R},{stderr:R}"));
            }
            return 0;
        }
        finally
        {
            if (state != IntPtr.Zero) Check(mc_destroy(state), "mc_destroy");
        }
    }

    public static int Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        CultureInfo.CurrentUICulture = CultureInfo.InvariantCulture;
        try
        {
            bool trace = Environment.GetEnvironmentVariable("MC_TRACE") == "1";
            if (trace) Check(mc_trace_start(), "CUPTI start");
            try { return Run(args); }
            finally { if (trace) Check(mc_trace_stop(), "CUPTI stop"); }
        }
        catch (Exception e) { Console.Error.WriteLine(e); return 1; }
    }
}
