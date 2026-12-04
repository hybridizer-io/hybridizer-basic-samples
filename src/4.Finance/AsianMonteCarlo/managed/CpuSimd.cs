using System;
using System.Numerics;

namespace HybridizerMonteCarlo;

internal static class CpuSimd
{
    static readonly Vector<uint> Offsets = BuildOffsets();
    static Vector<uint> BuildOffsets()
    {
        var offsets = new uint[Vector<uint>.Count];
        for (int i = 0; i < offsets.Length; ++i) offsets[i] = (uint)i;
        return new Vector<uint>(offsets);
    }

    public static void Lanes(int paths, int stride, int lane, double[] sums, double[] squares)
    {
        var count = new Vector<int>(paths);
        var step = new Vector<uint>((uint)stride);
        var indices = new Vector<uint>((uint)lane) + Offsets;
        var up = new Vector<float>((float)Kernel.Up64);
        var down = new Vector<float>((float)Kernel.Down64);
        var threshold = new Vector<uint>(Kernel.Threshold);
        var strike = new Vector<float>(100.0f);
        var invSteps = new Vector<float>(1.0f / Kernel.Steps);
        var seedSalt = new Vector<uint>(0x9e3779b9u);
        var m1 = new Vector<uint>(0x7feb352du);
        var m2 = new Vector<uint>(0x846ca68bu);
        var one = new Vector<uint>(1u);
        Vector<double> s0=default, s1=default, q0=default, q1=default;
        for (int p = lane; p < paths; p += stride, indices += step)
        {
            var state = indices ^ seedSalt;
            state ^= state >> 16; state *= m1;
            state ^= state >> 15; state *= m2;
            state ^= state >> 16;
            state = Vector.ConditionalSelect(Vector.Equals(state,Vector<uint>.Zero),one,state);

            var spot = strike;
            Vector<float> avg = default;
            for (int j = 0; j < Kernel.Steps; ++j)
            {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                spot *= Vector.ConditionalSelect(Vector.AsVectorInt32(Vector.LessThan(state,threshold)), up, down);
                avg += spot;
            }
            var cash = Vector.Max(avg * invSteps - strike, Vector<float>.Zero);
            cash = Vector.ConditionalSelect(Vector.LessThan(Vector.AsVectorInt32(indices),count),
                cash, Vector<float>.Zero);
            Vector.Widen(cash,out var low,out var high);
            s0+=low; q0+=low*low;
            s1+=high; q1+=high*high;
        }

        int half = Vector<double>.Count;
        int n = Math.Min(Vector<uint>.Count, stride-lane);
        for (int i = 0; i < n; ++i)
        {
            sums[lane+i] = i < half ? s0[i] : s1[i-half];
            squares[lane+i] = i < half ? q0[i] : q1[i-half];
        }
    }
}
