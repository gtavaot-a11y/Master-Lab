#include <JuceHeader.h>

// ===== DSP =====
constexpr int numEq = 8;
enum EqType { lowShelf, bell, highShelf, lowCutType, highCutType };
enum EqChannel { stereo, midOnly, sideOnly };

struct EqSettings { bool on = true; int type = bell, channel = stereo; float freq = 1000, gain = 0, q = 0.8f; };
struct BandSettings { float threshold = -22, ratio = 2, attack = 15, release = 160, makeup = 0; };

static const EqSettings eqDefaults[numEq] = {
    { true,  lowCutType,  stereo, 25.0f,    0.0f, 0.707f },
    { true,  lowShelf,    stereo, 90.0f,    0.0f, 0.707f },
    { true,  bell,        stereo, 240.0f,   0.0f, 0.9f },
    { true,  bell,        stereo, 500.0f,   0.0f, 0.9f },
    { true,  bell,        stereo, 1200.0f,  0.0f, 0.7f },
    { true,  bell,        stereo, 3500.0f,  0.0f, 0.7f },
    { true,  highShelf,   stereo, 10000.0f, 0.0f, 0.707f },
    { false, highCutType, stereo, 19000.0f, 0.0f, 0.707f } };

struct Settings
{
    Settings() { for (int i = 0; i < numEq; ++i) eq[i] = eqDefaults[i]; }
    EqSettings eq[numEq];
    BandSettings band[3];
    float input = 0, xLow = 150, xHigh = 3000, deharsh = 0, deharshThreshold = -28;
    float width = 1, saturation = 0.1f, gain = 0, ceiling = -1;
    bool monoBass = true;
};

static Settings scaled (Settings s, float strength)
{
    for (auto& e : s.eq) e.gain *= strength;
    for (auto& b : s.band) { b.ratio = 1.0f + (b.ratio - 1.0f) * strength; b.makeup *= strength; }
    s.deharsh *= strength;
    s.saturation *= strength;
    s.width = 1.0f + (s.width - 1.0f) * strength;
    return s;
}

static juce::IIRCoefficients eqCoefficients (const EqSettings& e, double sr)
{
    const double f = juce::jlimit (10.0, sr * 0.45, (double) e.freq);
    const double q = juce::jmax (0.1, (double) e.q);
    const float g = juce::Decibels::decibelsToGain (e.gain);
    switch (e.type)
    {
        case lowShelf:    return juce::IIRCoefficients::makeLowShelf (sr, f, q, g);
        case highShelf:   return juce::IIRCoefficients::makeHighShelf (sr, f, q, g);
        case lowCutType:  return juce::IIRCoefficients::makeHighPass (sr, f, q);
        case highCutType: return juce::IIRCoefficients::makeLowPass (sr, f, q);
        default:          return juce::IIRCoefficients::makePeakFilter (sr, f, q, g);
    }
}

static bool sameEq (const EqSettings& a, const EqSettings& b)
{
    return a.on == b.on && a.type == b.type && a.channel == b.channel && a.freq == b.freq && a.gain == b.gain && a.q == b.q;
}

// Look-ahead peak limiter. The output never exceeds the ceiling at its own sample rate.
class Limiter
{
public:
    void prepare (double sr, int lookAhead)
    {
        size = lookAhead + 1;
        for (auto& d : delay) d.assign ((size_t) size, 0.0f);
        held.assign ((size_t) size, 1.0f);
        queueValue.assign ((size_t) size, 1.0f);
        queueTime.assign ((size_t) size, 0);
        head = count = index = 0;
        time = 0;
        sum = (double) size;
        last = 1.0f;
        recover = (float) (1.0 - std::exp (-1.0 / (sr * 0.080)));
    }

    float process (float& left, float& right, float ceiling)
    {
        const float peak = juce::jmax (std::abs (left), std::abs (right));
        const float wanted = peak > ceiling ? ceiling / peak : 1.0f;

        // sliding minimum over the look-ahead window
        if (count > 0 && queueTime[(size_t) head] <= time - size) { head = (head + 1) % size; --count; }
        while (count > 0 && queueValue[(size_t) ((head + count - 1) % size)] >= wanted) --count;
        queueValue[(size_t) ((head + count) % size)] = wanted;
        queueTime[(size_t) ((head + count) % size)] = time;
        ++count;
        ++time;

        last = juce::jmin (queueValue[(size_t) head], last + (1.0f - last) * recover);
        sum += (double) last - (double) held[(size_t) index];
        held[(size_t) index] = last;
        const float g = (float) (sum / size);

        delay[0][(size_t) index] = left;
        delay[1][(size_t) index] = right;
        index = (index + 1) % size;
        left  = juce::jlimit (-ceiling, ceiling, delay[0][(size_t) index] * g);
        right = juce::jlimit (-ceiling, ceiling, delay[1][(size_t) index] * g);
        return g;
    }

private:
    std::vector<float> delay[2], held, queueValue;
    std::vector<juce::int64> queueTime;
    int size = 1, head = 0, count = 0, index = 0;
    juce::int64 time = 0;
    double sum = 1.0;
    float last = 1.0f, recover = 0.001f;
};

// input -> 8-band EQ -> de-harsh -> 3-band compression and width -> gain -> 4x saturation and limiter
class Chain
{
public:
    static constexpr int chunk = 256;
    float reduction[5] = { 0, 0, 0, 0, 0 };   // dB: low, mid, high, de-harsh, limiter

    void prepare (double sampleRate)
    {
        sr = sampleRate;
        const juce::dsp::ProcessSpec spec { sr, (juce::uint32) chunk, 2 };
        for (auto* f : { &lowSplit, &highSplit, &lowAlign }) { f->prepare (spec); f->reset(); }
        lowAlign.setType (juce::dsp::LinkwitzRileyFilterType::allpass);
        for (auto& band : filters) for (auto& f : band) f.reset();
        for (auto& f : harshFilter) { f.setCoefficients (juce::IIRCoefficients::makeBandPass (sr, 4200.0, 0.9)); f.reset(); }
        oversampling = std::make_unique<juce::dsp::Oversampling<float>> (
            (size_t) 2, (size_t) 2, juce::dsp::Oversampling<float>::filterHalfBandFIREquiripple, true, true);
        oversampling->initProcessing ((size_t) chunk);
        lookAhead = (int) (sr * 0.003);
        limiter.prepare (sr * 4.0, lookAhead * 4);
        for (auto& e : envelope) e = 0.0f;
        harshEnvelope = 0.0f;
        primed = false;
        eqPrimed = false;
    }

    int latency() const { return lookAhead + juce::roundToInt (oversampling->getLatencyInSamples()); }

    void process (juce::AudioBuffer<float>& buffer, const Settings& s)
    {
        for (auto& r : reduction) r = 0.0f;
        for (int start = 0; start < buffer.getNumSamples(); start += chunk)
        {
            float* pointers[] = { buffer.getWritePointer (0) + start, buffer.getWritePointer (1) + start };
            juce::AudioBuffer<float> view (pointers, 2, juce::jmin (chunk, buffer.getNumSamples() - start));
            processChunk (view, s);
        }
    }

private:
    float timeConstant (float ms) const { return (float) std::exp (-1.0 / (sr * 0.001 * ms)); }

    void processChunk (juce::AudioBuffer<float>& buffer, const Settings& s)
    {
        const int n = buffer.getNumSamples();

        // only rebuild the EQ filters that actually changed
        for (int b = 0; b < numEq; ++b)
        {
            if (eqPrimed && sameEq (s.eq[b], lastEq[b])) continue;
            const auto c = eqCoefficients (s.eq[b], sr);
            filters[b][0].setCoefficients (c);
            filters[b][1].setCoefficients (c);
            lastEq[b] = s.eq[b];
        }
        eqPrimed = true;

        lowSplit.setCutoffFrequency (s.xLow);
        highSplit.setCutoffFrequency (s.xHigh);
        lowAlign.setCutoffFrequency (s.xHigh);

        float attack[3], release[3];
        for (int b = 0; b < 3; ++b) { attack[b] = timeConstant (s.band[b].attack); release[b] = timeConstant (s.band[b].release); }
        const float harshAttack = timeConstant (3.0f), harshRelease = timeConstant (60.0f);

        // input, output, width and drive glide across the block so automation does not click
        const float inTarget = juce::Decibels::decibelsToGain (s.input);
        const float outTarget = juce::Decibels::decibelsToGain (s.gain);
        if (! primed) { lastIn = inTarget; lastOut = outTarget; lastWidth = s.width; lastSat = s.saturation; primed = true; }
        const float inStep = (inTarget - lastIn) / (float) n;
        const float outStep = (outTarget - lastOut) / (float) n;
        const float widthStep = (s.width - lastWidth) / (float) n;
        float inGain = lastIn, outGain = lastOut, widthNow = lastWidth;

        for (int i = 0; i < n; ++i)
        {
            inGain += inStep;
            outGain += outStep;
            widthNow += widthStep;

            float x[2] = { buffer.getSample (0, i) * inGain, buffer.getSample (1, i) * inGain };
            for (int b = 0; b < numEq; ++b)
            {
                if (! s.eq[b].on) continue;
                if (s.eq[b].channel == stereo)
                {
                    x[0] = filters[b][0].processSingleSampleRaw (x[0]);
                    x[1] = filters[b][1].processSingleSampleRaw (x[1]);
                }
                else
                {
                    float mid = 0.5f * (x[0] + x[1]), side = 0.5f * (x[0] - x[1]);
                    auto& target = s.eq[b].channel == midOnly ? mid : side;
                    target = filters[b][0].processSingleSampleRaw (target);
                    x[0] = mid + side;
                    x[1] = mid - side;
                }
            }

            // dynamic cut around 4 kHz, only when that area gets loud
            const float h[2] = { harshFilter[0].processSingleSampleRaw (x[0]), harshFilter[1].processSingleSampleRaw (x[1]) };
            const float harshLevel = juce::jmax (std::abs (h[0]), std::abs (h[1]));
            const float hk = harshLevel > harshEnvelope ? harshAttack : harshRelease;
            harshEnvelope = hk * harshEnvelope + (1.0f - hk) * harshLevel;
            const float harshOver = juce::Decibels::gainToDecibels (harshEnvelope) - s.deharshThreshold;
            const float harshCut = juce::jlimit (0.0f, 12.0f, harshOver * 0.75f) * s.deharsh;
            reduction[3] = juce::jmax (reduction[3], harshCut);
            const float remove = 1.0f - juce::Decibels::decibelsToGain (-harshCut);
            for (int c = 0; c < 2; ++c) x[c] -= remove * h[c];

            float band[3][2];
            for (int c = 0; c < 2; ++c)
            {
                float low, rest;
                lowSplit.processSample (c, x[c], low, rest);
                band[0][c] = lowAlign.processSample (c, low);
                highSplit.processSample (c, rest, band[1][c], band[2][c]);
            }
            float out[2] = { 0.0f, 0.0f };
            for (int b = 0; b < 3; ++b)
            {
                const float level = juce::jmax (std::abs (band[b][0]), std::abs (band[b][1]));
                const float k = level > envelope[b] ? attack[b] : release[b];
                envelope[b] = k * envelope[b] + (1.0f - k) * level;
                const float over = juce::Decibels::gainToDecibels (envelope[b]) - s.band[b].threshold;
                const float cut = over > 0.0f ? over * (1.0f - 1.0f / s.band[b].ratio) : 0.0f;
                reduction[b] = juce::jmax (reduction[b], cut);
                const float g = juce::Decibels::decibelsToGain (s.band[b].makeup - cut);
                const float mid = 0.5f * (band[b][0] + band[b][1]) * g;
                float side = 0.5f * (band[b][0] - band[b][1]) * g;
                side *= b == 0 ? (s.monoBass ? 0.0f : 1.0f) : widthNow;
                out[0] += mid + side;
                out[1] += mid - side;
            }
            buffer.setSample (0, i, out[0] * outGain);
            buffer.setSample (1, i, out[1] * outGain);
        }
        lastIn = inTarget;
        lastOut = outTarget;
        lastWidth = s.width;

        juce::dsp::AudioBlock<float> block (buffer);
        auto up = oversampling->processSamplesUp (block);
        auto* left = up.getChannelPointer (0);
        auto* right = up.getChannelPointer (1);
        const float limit = juce::Decibels::decibelsToGain (s.ceiling - 0.2f);
        const float satStep = (s.saturation - lastSat) / (float) up.getNumSamples();
        float sat = lastSat;
        float lowest = 1.0f;
        for (size_t i = 0; i < up.getNumSamples(); ++i)
        {
            sat += satStep;
            const float drive = 1.0f + 2.0f * sat;
            left[i]  += sat * (std::tanh (drive * left[i]) / drive - left[i]);
            right[i] += sat * (std::tanh (drive * right[i]) / drive - right[i]);
            lowest = juce::jmin (lowest, limiter.process (left[i], right[i], limit));
        }
        lastSat = s.saturation;
        reduction[4] = juce::jmax (reduction[4], -juce::Decibels::gainToDecibels (lowest));
        oversampling->processSamplesDown (block);

        const float ceiling = juce::Decibels::decibelsToGain (s.ceiling);
        for (int c = 0; c < 2; ++c)
            juce::FloatVectorOperations::clip (buffer.getWritePointer (c), buffer.getReadPointer (c), -ceiling, ceiling, n);
    }

    double sr = 44100.0;
    int lookAhead = 132;
    juce::IIRFilter filters[numEq][2], harshFilter[2];
    juce::dsp::LinkwitzRileyFilter<float> lowSplit, highSplit, lowAlign;
    std::unique_ptr<juce::dsp::Oversampling<float>> oversampling;
    Limiter limiter;
    float envelope[3] = { 0, 0, 0 }, harshEnvelope = 0;
    EqSettings lastEq[numEq];
    bool eqPrimed = false, primed = false;
    float lastIn = 1.0f, lastOut = 1.0f, lastWidth = 1.0f, lastSat = 0.0f;
};

// Streaming loudness meter based on ITU-R BS.1770 (momentary, short-term, gated integrated)
class Loudness
{
public:
    void prepare (double sr)
    {
        blockSize = (int) (sr * 0.1);

        // exact BS.1770 K-weighting (head-related shelf, then RLB high-pass), derived for any sample rate
        const double pi = juce::MathConstants<double>::pi;
        const double f1 = 1681.974450955533, gain1 = 3.999843853973347, q1 = 0.7071752369554196;
        const double k1 = std::tan (pi * f1 / sr);
        const double vh = std::pow (10.0, gain1 / 20.0), vb = std::pow (vh, 0.4996667741545416);
        const double a01 = 1.0 + k1 / q1 + k1 * k1;
        const juce::IIRCoefficients shelfCoefficients ((vh + vb * k1 / q1 + k1 * k1) / a01, 2.0 * (k1 * k1 - vh) / a01,
                                                       (vh - vb * k1 / q1 + k1 * k1) / a01, 1.0,
                                                       2.0 * (k1 * k1 - 1.0) / a01, (1.0 - k1 / q1 + k1 * k1) / a01);
        const double f2 = 38.13547087602444, q2 = 0.5003270373238773;
        const double k2 = std::tan (pi * f2 / sr);
        const double a02 = 1.0 + k2 / q2 + k2 * k2;
        const juce::IIRCoefficients highPassCoefficients (1.0, -2.0, 1.0, 1.0, 2.0 * (k2 * k2 - 1.0) / a02, (1.0 - k2 / q2 + k2 * k2) / a02);

        for (int c = 0; c < 2; ++c)
        {
            shelf[c].setCoefficients (shelfCoefficients);
            highPass[c].setCoefficients (highPassCoefficients);
            shelf[c].reset();
            highPass[c].reset();
        }
        reset();
    }

    void reset()
    {
        std::fill (std::begin (ring), std::end (ring), 0.0);
        std::fill (std::begin (bins), std::end (bins), 0);
        std::fill (std::begin (binPower), std::end (binPower), 0.0);
        sum = 0.0;
        filled = blocks = 0;
        momentary = shortTerm = integrated = -100.0f;
    }

    void process (const juce::AudioBuffer<float>& buffer)
    {
        for (int i = 0; i < buffer.getNumSamples(); ++i)
        {
            for (int c = 0; c < 2; ++c)
            {
                const float x = highPass[c].processSingleSampleRaw (shelf[c].processSingleSampleRaw (buffer.getSample (c, i)));
                sum += (double) x * x;
            }
            if (++filled >= blockSize) finishBlock();
        }
    }

    float momentary = -100.0f, shortTerm = -100.0f, integrated = -100.0f;

private:
    static float toLufs (double p) { return p > 1.0e-10 ? (float) (-0.691 + 10.0 * std::log10 (p)) : -100.0f; }

    double average (int count) const
    {
        const int used = juce::jmin (count, blocks);
        double total = 0.0;
        for (int i = 0; i < used; ++i) total += ring[(blocks - 1 - i) % 30];
        return used > 0 ? total / used : 0.0;
    }

    void finishBlock()
    {
        ring[blocks % 30] = sum / filled;
        ++blocks;
        sum = 0.0;
        filled = 0;
        momentary = toLufs (average (4));
        shortTerm = toLufs (average (30));
        if (blocks < 4 || momentary <= -70.0f) return;
        const int bin = juce::jlimit (0, 799, (int) ((momentary + 70.0f) * 10.0f));
        ++bins[bin];
        binPower[bin] += average (4);
        auto gated = [this] (int from)
        {
            double power = 0.0;
            juce::int64 count = 0;
            for (int i = from; i < 800; ++i) { power += binPower[i]; count += bins[i]; }
            return count > 0 ? power / (double) count : 0.0;
        };
        const float relative = toLufs (gated (0)) - 10.0f;
        integrated = toLufs (gated (juce::jlimit (0, 799, (int) ((relative + 70.0f) * 10.0f))));
    }

    juce::IIRFilter shelf[2], highPass[2];
    double ring[30] = {}, binPower[800] = {}, sum = 0.0;
    int bins[800] = {}, blockSize = 4410, filled = 0, blocks = 0;
};

static float measure (const juce::AudioBuffer<float>& audio, double sr)
{
    auto meter = std::make_unique<Loudness>();
    meter->prepare (sr);
    meter->process (audio);
    return meter->integrated;
}

static float bandLevel (const juce::AudioBuffer<float>& input, double sr, double from, double to)
{
    double total = 0.0;
    for (int c = 0; c < 2; ++c)
    {
        juce::AudioBuffer<float> copy (1, input.getNumSamples());
        copy.copyFrom (0, 0, input, c, 0, input.getNumSamples());
        for (int pass = 0; pass < 2; ++pass)
        {
            juce::IIRFilter hp, lp;
            hp.setCoefficients (juce::IIRCoefficients::makeHighPass (sr, from));
            lp.setCoefficients (juce::IIRCoefficients::makeLowPass (sr, juce::jmin (to, sr * 0.45)));
            hp.processSamples (copy.getWritePointer (0), copy.getNumSamples());
            lp.processSamples (copy.getWritePointer (0), copy.getNumSamples());
        }
        const double rms = copy.getRMSLevel (0, 0, copy.getNumSamples());
        total += rms * rms;
    }
    return (float) (10.0 * std::log10 (total * 0.5 + 1.0e-12));
}

// Six analysis ranges, each matched to EQ bands 2-7
constexpr int numRanges = 6;
static const double rangeEdges[numRanges][2] = { { 30, 160 }, { 160, 350 }, { 350, 700 }, { 700, 2000 }, { 2000, 6000 }, { 7000, 16000 } };

struct Reference
{
    bool loaded = false;
    float lufs = -11, bands[numRanges] = {};
    juce::String name;
};

static Reference analyseReference (const juce::AudioBuffer<float>& audio, double sr)
{
    Reference r;
    r.lufs = measure (audio, sr);
    for (int i = 0; i < numRanges; ++i) r.bands[i] = bandLevel (audio, sr, rangeEdges[i][0], rangeEdges[i][1]);
    r.loaded = r.lufs > -60.0f;
    return r;
}

// Rule-based analysis: tone balance (style or reference), dynamics and stereo checks, band thresholds, then a loudness search
static Settings autoMaster (const juce::AudioBuffer<float>& audio, double sr, Settings s, int style, float target,
                            float strength, const Reference& reference, float& before, float& after,
                            const std::function<bool()>& cancelled)
{
    // level of each range relative to the 700-2000 Hz range: Balanced, Warm, Bright, Punchy, Loud
    const float goals[5][numRanges] = { { 5, 3, 2, 0, -6, -12 }, { 7, 4, 2, 0, -8, -15 }, { 4, 1, 1, 0, -4, -9 },
                                        { 8, 2, 1, 0, -5, -11 }, { 7, 2, 1, 0, -5, -10 } };
    const float ratios[]  = { 1.8f, 1.8f, 1.7f, 2.2f, 3.0f };
    const float drives[]  = { 0.12f, 0.3f, 0.08f, 0.15f, 0.3f };
    const float widths[]  = { 1.1f, 1.0f, 1.2f, 1.1f, 1.05f };

    before = measure (audio, sr);
    s.input = juce::jlimit (-12.0f, 12.0f, -18.0f - before);

    // dynamics and stereo checks on the listened audio
    const int frames = audio.getNumSamples();
    const float peakDb = juce::Decibels::gainToDecibels (audio.getMagnitude (0, frames), -100.0f);
    const float rmsDb = juce::Decibels::gainToDecibels (0.5f * (audio.getRMSLevel (0, 0, frames) + audio.getRMSLevel (1, 0, frames)), -100.0f);
    const float crest = peakDb - rmsDb;
    // a song that is already squashed (low crest factor) gets gentler compression
    const float dynamics = juce::jlimit (0.4f, 1.0f, (crest - 6.0f) / 6.0f);
    double midPower = 0.0, sidePower = 0.0;
    const float* l = audio.getReadPointer (0);
    const float* r = audio.getReadPointer (1);
    for (int i = 0; i < frames; ++i)
    {
        const double m = 0.5 * ((double) l[i] + (double) r[i]), d = 0.5 * ((double) l[i] - (double) r[i]);
        midPower += m * m;
        sidePower += d * d;
    }
    const float sideRatio = (float) std::sqrt (sidePower / (midPower + 1.0e-12));

    float level[numRanges], wanted[numRanges], mean = 0.0f;
    for (int i = 0; i < numRanges; ++i) level[i] = bandLevel (audio, sr, rangeEdges[i][0], rangeEdges[i][1]);
    for (int i = 0; i < numRanges; ++i)
    {
        wanted[i] = reference.loaded ? reference.bands[i] - level[i] : goals[style][i] - (level[i] - level[3]);
        mean += wanted[i] / numRanges;
    }
    for (int i = 0; i < numRanges; ++i)
    {
        auto& e = s.eq[i + 1];
        e = eqDefaults[i + 1];
        const float limit = reference.loaded ? 6.0f : 3.0f;
        e.gain = juce::jlimit (-limit, limit, (reference.loaded ? 0.6f * (wanted[i] - mean) : 0.35f * wanted[i]));
    }
    const double edges[3][2] = { { 30.0, s.xLow }, { s.xLow, s.xHigh }, { s.xHigh, 16000.0 } };
    const float attacks[] = { 30, 15, 5 }, releases[] = { 220, 160, 100 };
    const float ratio = 1.0f + (ratios[style] - 1.0f) * dynamics;
    for (int b = 0; b < 3; ++b)
    {
        const float t = juce::jlimit (-45.0f, -6.0f, bandLevel (audio, sr, edges[b][0], edges[b][1]) + s.input + 5.0f);
        s.band[b] = { t, ratio, attacks[b], releases[b], 0.0f };
    }
    s.deharsh = 0.35f;
    s.deharshThreshold = juce::jlimit (-50.0f, -10.0f, bandLevel (audio, sr, 3000.0, 6000.0) + s.input + 6.0f);
    s.saturation = drives[style];
    // a song that is already very wide is not widened further
    s.width = sideRatio > 0.6f ? juce::jmin (widths[style], 1.0f) : widths[style];
    if (reference.loaded) target = juce::jlimit (-16.0f, -7.0f, reference.lufs);

    // search the output gain until the rendered loudness hits the target (stops early once within 0.05 LU)
    float lo = -12.0f, hi = 24.0f, best = 0.0f, bestError = 1000.0f;
    after = before;
    for (int step = 0; step < 12 && ! cancelled(); ++step)
    {
        s.gain = 0.5f * (lo + hi);
        juce::AudioBuffer<float> test;
        test.makeCopyOf (audio);
        auto chain = std::make_unique<Chain>();
        chain->prepare (sr);
        chain->process (test, scaled (s, strength));
        const float result = measure (test, sr);
        if (std::abs (result - target) < bestError) { bestError = std::abs (result - target); best = s.gain; after = result; }
        if (bestError < 0.05f) break;
        if (result < target) lo = s.gain; else hi = s.gain;
    }
    s.gain = best;
    return s;
}

// ===== Plugin =====
static juce::String eqId (int band, const char* what) { return "eq" + juce::String (band) + what; }
static juce::String bandId (int band, const char* what) { return "b" + juce::String (band) + what; }

static const juce::StringArray presetNames { "Default", "Streaming Clean", "Warm Pop", "Hip-Hop Punch", "EDM Loud", "Vocal Smooth" };

class MasterProcessor : public juce::AudioProcessor, private juce::Thread
{
public:
    static constexpr int fftSize = 2048;
    enum Job { idle, listening, ready, analysing, finished, loadingRef, loadedRef };

    juce::UndoManager undo;
    juce::AudioProcessorValueTreeState params;
    std::atomic<int> job { idle }, position { 0 };
    std::atomic<float> momentary { -100 }, shortTerm { -100 }, integrated { -100 }, truePeak { 0 };
    std::atomic<float> reduction[5];
    std::atomic<bool> resetMeters { false }, spectrumReady { false };
    float spectrum[fftSize] = {};
    double rate = 44100.0;
    Settings suggestion;
    float lufsBefore = 0, lufsAfter = 0, sourcePeakDb = -100.0f;
    Reference reference;            // message thread only
    juce::File pendingFile;         // reference loading runs on the analysis thread
    Reference pendingReference;
    bool referenceOk = false;
    int slot = 0;

    MasterProcessor()
        : AudioProcessor (BusesProperties().withInput ("In", juce::AudioChannelSet::stereo(), true)
                                           .withOutput ("Out", juce::AudioChannelSet::stereo(), true)),
          juce::Thread ("Master Lab analysis"),
          params (*this, &undo, "params", layout())
    {
        for (auto& r : reduction) r = 0.0f;
        auto raw = [this] (const juce::String& id) { return params.getRawParameterValue (id); };
        const char* eqNames[] = { "on", "type", "chan", "freq", "gain", "q" };
        for (int b = 0; b < numEq; ++b)
            for (int k = 0; k < 6; ++k) eqRaw[b][k] = raw (eqId (b, eqNames[k]));
        const char* bandNames[] = { "thr", "ratio", "att", "rel", "makeup" };
        for (int b = 0; b < 3; ++b)
            for (int k = 0; k < 5; ++k) bandRaw[b][k] = raw (bandId (b, bandNames[k]));
        const char* names[] = { "input", "xlow", "xhigh", "harsh", "harshthr", "width", "sat", "gain", "ceiling", "mono", "strength", "match", "bypass" };
        for (int i = 0; i < 13; ++i) mainRaw[i] = raw (names[i]);
        slots[0] = params.copyState();
        slots[1] = params.copyState();
    }

    ~MasterProcessor() override { stopThread (20000); }

    static juce::AudioProcessorValueTreeState::ParameterLayout layout()
    {
        juce::AudioProcessorValueTreeState::ParameterLayout l;
        auto knob = [&l] (const juce::String& id, const juce::String& name, float lo, float hi, float def, float centre = 0.0f)
        {
            juce::NormalisableRange<float> range (lo, hi, 0.01f);
            if (centre > 0.0f) range.setSkewForCentre (centre);
            l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { id, 3 }, name, range, def));
        };
        auto toggle = [&l] (const juce::String& id, const juce::String& name, bool def)
        {
            l.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { id, 3 }, name, def));
        };
        auto choice = [&l] (const juce::String& id, const juce::String& name, juce::StringArray items, int def)
        {
            l.add (std::make_unique<juce::AudioParameterChoice> (juce::ParameterID { id, 3 }, name, items, def));
        };
        for (int b = 0; b < numEq; ++b)
        {
            const auto& d = eqDefaults[b];
            const auto n = "EQ " + juce::String (b + 1) + " ";
            toggle (eqId (b, "on"), n + "On", d.on);
            choice (eqId (b, "type"), n + "Type", { "Low Shelf", "Bell", "High Shelf", "Low Cut", "High Cut" }, d.type);
            choice (eqId (b, "chan"), n + "Channel", { "Stereo", "Mid", "Side" }, d.channel);
            knob (eqId (b, "freq"), n + "Frequency", 20, 20000, d.freq, 1000);
            knob (eqId (b, "gain"), n + "Gain", -12, 12, d.gain);
            knob (eqId (b, "q"), n + "Q", 0.2f, 8, d.q, 1);
        }
        const char* bandName[] = { "Low", "Mid", "High" };
        const float thr[] = { -20, -22, -26 }, att[] = { 30, 15, 5 }, rel[] = { 220, 160, 100 };
        for (int b = 0; b < 3; ++b)
        {
            const juce::String n (bandName[b]);
            knob (bandId (b, "thr"), n + " Threshold", -60, 0, thr[b]);
            knob (bandId (b, "ratio"), n + " Ratio", 1, 10, 1.8f, 3);
            knob (bandId (b, "att"), n + " Attack", 0.5f, 150, att[b], 20);
            knob (bandId (b, "rel"), n + " Release", 20, 800, rel[b], 160);
            knob (bandId (b, "makeup"), n + " Makeup", -6, 12, 0);
        }
        choice ("style", "Style", { "Balanced", "Warm", "Bright", "Punchy", "Loud" }, 0);
        knob ("target", "Target LUFS", -16, -7, -11);
        knob ("input", "Input", -12, 12, 0);
        knob ("xlow", "Low Crossover", 60, 400, 150);
        knob ("xhigh", "High Crossover", 1000, 8000, 3000, 3000);
        knob ("harsh", "De-Harsh", 0, 1, 0);
        knob ("harshthr", "De-Harsh Threshold", -60, 0, -28);
        knob ("width", "Width", 0, 1.6f, 1);
        knob ("sat", "Saturation", 0, 1, 0.1f);
        knob ("gain", "Maximize", -12, 24, 0);
        knob ("ceiling", "Ceiling", -6, -0.1f, -1);
        toggle ("mono", "Mono Bass", true);
        knob ("strength", "Strength", 0, 1, 1);
        toggle ("useref", "Use Reference", true);
        toggle ("match", "Level Match", false);
        toggle ("bypass", "Bypass", false);
        return l;
    }

    float value (const juce::String& id) const { return params.getRawParameterValue (id)->load(); }

    EqSettings eqSettings (int b) const
    {
        return { eqRaw[b][0]->load() > 0.5f, (int) eqRaw[b][1]->load(), (int) eqRaw[b][2]->load(),
                 eqRaw[b][3]->load(), eqRaw[b][4]->load(), eqRaw[b][5]->load() };
    }

    Settings current() const
    {
        Settings s;
        for (int b = 0; b < numEq; ++b) s.eq[b] = eqSettings (b);
        for (int b = 0; b < 3; ++b)
            s.band[b] = { bandRaw[b][0]->load(), bandRaw[b][1]->load(), bandRaw[b][2]->load(), bandRaw[b][3]->load(), bandRaw[b][4]->load() };
        auto m = [this] (int i) { return mainRaw[i]->load(); };
        s.input = m (0); s.xLow = m (1); s.xHigh = m (2); s.deharsh = m (3); s.deharshThreshold = m (4);
        s.width = m (5); s.saturation = m (6); s.gain = m (7); s.ceiling = m (8); s.monoBass = m (9) > 0.5f;
        return s;
    }

    void set (const juce::String& id, float v)
    {
        auto* p = params.getParameter (id);
        p->beginChangeGesture();
        p->setValueNotifyingHost (p->convertTo0to1 (v));
        p->endChangeGesture();
    }

    // ----- workflow (message thread) -----
    void switchSlot (int next)
    {
        if (next == slot) return;
        slots[slot] = params.copyState();
        slot = next;
        params.replaceState (slots[slot].createCopy());
    }
    void copyToOtherSlot() { slots[1 - slot] = params.copyState(); }

    void loadPreset (int index)
    {
        undo.beginNewTransaction();
        for (auto* p : getParameters())
        {
            p->beginChangeGesture();
            p->setValueNotifyingHost (p->getDefaultValue());
            p->endChangeGesture();
        }
        auto all = [this] (const char* what, float v) { for (int b = 0; b < 3; ++b) set (bandId (b, what), v); };
        if (index == 1) { set ("target", -14); all ("ratio", 1.5f); set ("sat", 0.05f); }
        if (index == 2) { set ("style", 1); set (eqId (1, "gain"), 1.5f); set (eqId (6, "gain"), 1.0f); set ("sat", 0.25f); }
        if (index == 3) { set ("style", 3); set ("target", -9); set (eqId (1, "gain"), 2.5f); set (eqId (3, "gain"), -1.5f); all ("ratio", 2.2f); }
        if (index == 4) { set ("style", 4); set ("target", -8); set (eqId (1, "gain"), 1.5f); set (eqId (6, "gain"), 1.5f); all ("ratio", 2.8f); set ("width", 1.2f); }
        if (index == 5) { set ("harsh", 0.6f); set (eqId (2, "gain"), -1.5f); set (eqId (6, "gain"), 1.0f); }
        resetMeters = true;
    }

    bool savePreset (const juce::File& file)
    {
        auto xml = params.copyState().createXml();
        return xml != nullptr && xml->writeTo (file);
    }
    bool openPreset (const juce::File& file)
    {
        auto xml = juce::XmlDocument::parse (file);
        if (xml == nullptr || ! xml->hasTagName (params.state.getType())) return false;
        params.replaceState (juce::ValueTree::fromXml (*xml));
        return true;
    }

    // Decoding and analysing a song takes a while, so it runs on the background thread.
    bool startReferenceLoad (const juce::File& file)
    {
        if (isThreadRunning() || job != idle) return false;
        pendingFile = file;
        job = loadingRef;
        startThread();
        return true;
    }

    void finishReferenceLoad()
    {
        if (referenceOk)
        {
            reference = pendingReference;
            set ("useref", 1.0f);
        }
        job = idle;
    }

    // ----- audio -----
    void prepareToPlay (double sr, int) override
    {
        stopThread (20000);
        job = idle;
        position = 0;
        rate = sr;
        take.setSize (2, (int) (sr * 15.0));
        chain.prepare (sr);
        inMeter.prepare (sr);
        outMeter.prepare (sr);
        peakDetector.initProcessing ((size_t) Chain::chunk);
        peakDetector.reset();
        dryDelay.setSize (2, chain.latency() + 1);
        dryDelay.clear();
        dryIndex = fill = 0;
        matchGain.reset (sr, 0.2);
        matchGain.setCurrentAndTargetValue (1.0f);
        bypassMix.reset (sr, 0.02);
        bypassMix.setCurrentAndTargetValue (1.0f);
        setLatencySamples (chain.latency());
    }
    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& b) const override
    {
        return b.getMainOutputChannelSet() == juce::AudioChannelSet::stereo()
            && b.getMainInputChannelSet() == juce::AudioChannelSet::stereo();
    }

    void startListening() { if (! isThreadRunning() && job != loadedRef) { position = 0; job = listening; } }
    void stopListening()  { int expected = listening; job.compare_exchange_strong (expected, ready); }

    void startAnalysis()
    {
        if (isThreadRunning()) return;
        styleChoice = (int) value ("style");
        targetChoice = value ("target");
        strengthChoice = value ("strength");
        baseChoice = current();
        referenceChoice = reference;
        if (value ("useref") < 0.5f) referenceChoice.loaded = false;
        job = analysing;
        startThread();
    }

    void apply()
    {
        const auto& s = suggestion;
        undo.beginNewTransaction();
        for (int b = 1; b <= numRanges; ++b)
        {
            const auto& e = s.eq[b];
            set (eqId (b, "on"), e.on ? 1.0f : 0.0f);
            set (eqId (b, "type"), (float) e.type);
            set (eqId (b, "chan"), (float) e.channel);
            set (eqId (b, "freq"), e.freq);
            set (eqId (b, "gain"), e.gain);
            set (eqId (b, "q"), e.q);
        }
        for (int b = 0; b < 3; ++b)
        {
            set (bandId (b, "thr"), s.band[b].threshold);
            set (bandId (b, "ratio"), s.band[b].ratio);
            set (bandId (b, "att"), s.band[b].attack);
            set (bandId (b, "rel"), s.band[b].release);
            set (bandId (b, "makeup"), s.band[b].makeup);
        }
        set ("input", s.input);
        set ("harsh", s.deharsh);
        set ("harshthr", s.deharshThreshold);
        set ("width", s.width);
        set ("sat", s.saturation);
        set ("gain", s.gain);
        resetMeters = true;
        job = idle;
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        if (resetMeters.exchange (false)) { outMeter.reset(); truePeak = 0.0f; }
        for (int start = 0; start < buffer.getNumSamples(); start += Chain::chunk)
        {
            float* pointers[] = { buffer.getWritePointer (0) + start, buffer.getWritePointer (1) + start };
            juce::AudioBuffer<float> view (pointers, 2, juce::jmin (Chain::chunk, buffer.getNumSamples() - start));
            processChunk (view);
        }
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Master Lab"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& d) override
    {
        if (auto xml = params.copyState().createXml())
        {
            xml->setAttribute ("refLoaded", reference.loaded);
            xml->setAttribute ("refName", reference.name);
            xml->setAttribute ("refLufs", (double) reference.lufs);
            for (int i = 0; i < numRanges; ++i) xml->setAttribute ("ref" + juce::String (i), (double) reference.bands[i]);
            copyXmlToBinary (*xml, d);
        }
    }
    void setStateInformation (const void* d, int bytes) override
    {
        if (auto xml = getXmlFromBinary (d, bytes))
        {
            if (! xml->hasTagName (params.state.getType())) return;   // not a Master Lab state
            reference.loaded = xml->getBoolAttribute ("refLoaded");
            reference.name = xml->getStringAttribute ("refName");
            reference.lufs = (float) xml->getDoubleAttribute ("refLufs", -11.0);
            for (int i = 0; i < numRanges; ++i) reference.bands[i] = (float) xml->getDoubleAttribute ("ref" + juce::String (i));
            params.replaceState (juce::ValueTree::fromXml (*xml));
            // the restored state starts a fresh session: no undo history, both A/B slots equal to it
            undo.clear();
            slots[0] = params.copyState();
            slots[1] = params.copyState();
            slot = 0;
        }
    }

private:
    void run() override
    {
        if (job == loadingRef)
        {
            referenceOk = false;
            juce::AudioFormatManager formats;
            formats.registerBasicFormats();
            std::unique_ptr<juce::AudioFormatReader> reader (formats.createReaderFor (pendingFile));
            if (reader != nullptr && reader->sampleRate >= 32000.0 && reader->lengthInSamples >= (juce::int64) (reader->sampleRate * 3.0))
            {
                // up to 60 seconds from the middle of the song
                const int n = (int) juce::jmin (reader->lengthInSamples, (juce::int64) (reader->sampleRate * 60.0));
                juce::AudioBuffer<float> audio (2, n);
                reader->read (&audio, 0, n, (reader->lengthInSamples - n) / 2, true, true);
                if (threadShouldExit()) return;
                auto result = analyseReference (audio, reader->sampleRate);
                if (threadShouldExit()) return;
                if (result.loaded)
                {
                    result.name = pendingFile.getFileNameWithoutExtension();
                    pendingReference = result;
                    referenceOk = true;
                }
            }
            job = loadedRef;
            return;
        }

        const int n = position.load();
        juce::AudioBuffer<float> audio (2, n);
        for (int c = 0; c < 2; ++c) audio.copyFrom (c, 0, take, c, 0, n);
        sourcePeakDb = juce::Decibels::gainToDecibels (audio.getMagnitude (0, n), -100.0f);
        float before = 0, after = 0;
        const auto result = autoMaster (audio, rate, baseChoice, styleChoice, targetChoice, strengthChoice,
                                        referenceChoice, before, after, [this] { return threadShouldExit(); });
        if (threadShouldExit()) return;
        suggestion = result;
        lufsBefore = before;
        lufsAfter = after;
        job = finished;
    }
    void processChunk (juce::AudioBuffer<float>& buffer)
    {
        const int n = buffer.getNumSamples();
        if (job == listening && buffer.getMagnitude (0, n) > 0.001f)
        {
            const int pos = position.load();
            const int count = juce::jmin (n, take.getNumSamples() - pos);
            for (int c = 0; c < 2; ++c) take.copyFrom (c, pos, buffer, c, 0, count);
            position = pos + count;
            if (pos + count >= take.getNumSamples()) stopListening();
        }

        // original signal, delayed to line up with the processed one
        float original[2][Chain::chunk];
        const int length = dryDelay.getNumSamples();
        for (int i = 0; i < n; ++i)
        {
            const int next = (dryIndex + 1) % length;
            for (int c = 0; c < 2; ++c)
            {
                dryDelay.setSample (c, dryIndex, buffer.getSample (c, i));
                original[c][i] = dryDelay.getSample (c, next);
            }
            dryIndex = next;
        }
        float* originalPointers[] = { original[0], original[1] };
        juce::AudioBuffer<float> originalView (originalPointers, 2, n);
        inMeter.process (originalView);

        chain.process (buffer, scaled (current(), mainRaw[10]->load()));
        for (int b = 0; b < 5; ++b) reduction[b] = juce::jmax (reduction[b].load(), chain.reduction[b]);
        outMeter.process (buffer);
        momentary = outMeter.momentary;
        shortTerm = outMeter.shortTerm;
        integrated = outMeter.integrated;

        // preview-only options are ignored during export
        const bool offline = isNonRealtime();
        const bool bypass = ! offline && mainRaw[12]->load() > 0.5f;
        const bool match = ! offline && mainRaw[11]->load() > 0.5f;
        float target = 1.0f;
        if (match && inMeter.shortTerm > -60.0f && outMeter.shortTerm > -60.0f)
            target = juce::Decibels::decibelsToGain (juce::jlimit (-24.0f, 0.0f, inMeter.shortTerm - outMeter.shortTerm));
        if (offline)
        {
            matchGain.setCurrentAndTargetValue (1.0f);
            bypassMix.setCurrentAndTargetValue (1.0f);
        }
        else
        {
            matchGain.setTargetValue (target);
            bypassMix.setTargetValue (bypass ? 0.0f : 1.0f);
        }
        matchGain.applyGain (buffer, n);

        // bypass crossfades between the processed and the original (latency-aligned) signal
        for (int i = 0; i < n; ++i)
        {
            const float wet = bypassMix.getNextValue();
            for (int c = 0; c < 2; ++c)
                buffer.setSample (c, i, wet * buffer.getSample (c, i) + (1.0f - wet) * original[c][i]);
        }

        juce::dsp::AudioBlock<float> block (buffer);
        auto up = peakDetector.processSamplesUp (block);
        for (size_t c = 0; c < 2; ++c)
        {
            const auto range = juce::FloatVectorOperations::findMinAndMax (up.getChannelPointer (c), (int) up.getNumSamples());
            truePeak = juce::jmax (truePeak.load(), -range.getStart(), range.getEnd());
        }

        for (int i = 0; i < n && ! spectrumReady; ++i)
        {
            spectrum[fill] = 0.5f * (buffer.getSample (0, i) + buffer.getSample (1, i));
            if (++fill >= fftSize) { fill = 0; spectrumReady = true; }
        }
    }

    Chain chain;
    Loudness inMeter, outMeter;
    juce::dsp::Oversampling<float> peakDetector { 2, 2, juce::dsp::Oversampling<float>::filterHalfBandFIREquiripple, true };
    juce::AudioBuffer<float> take, dryDelay;
    juce::SmoothedValue<float> matchGain, bypassMix;
    juce::ValueTree slots[2];
    std::atomic<float>* eqRaw[numEq][6];
    std::atomic<float>* bandRaw[3][5];
    std::atomic<float>* mainRaw[13];
    Settings baseChoice;
    Reference referenceChoice;
    int dryIndex = 0, fill = 0, styleChoice = 0;
    float targetChoice = -11.0f, strengthChoice = 1.0f;
};

// ===== Interface =====
namespace theme
{
    const juce::Colour back { 0xff090c11 }, panel { 0xff131922 }, raised { 0xff1b2330 }, line { 0xff273142 },
                       text { 0xffedf2f8 }, dim { 0xff7d8a9f }, accent { 0xff2fe0bd }, blue { 0xff4a9dff },
                       warm { 0xffffb84d }, red { 0xffff5c6c };
    inline juce::Font font (float size, bool bold = false)
    {
        return juce::Font (juce::FontOptions (size, bold ? juce::Font::bold : juce::Font::plain));
    }
}

class MasterLook : public juce::LookAndFeel_V4
{
public:
    MasterLook()
    {
        setColour (juce::Slider::textBoxTextColourId, theme::text);
        setColour (juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
        setColour (juce::ComboBox::textColourId, theme::text);
        setColour (juce::PopupMenu::backgroundColourId, theme::raised);
        setColour (juce::PopupMenu::textColourId, theme::text);
        setColour (juce::PopupMenu::highlightedBackgroundColourId, theme::accent);
        setColour (juce::PopupMenu::highlightedTextColourId, theme::back);
    }

    void drawRotarySlider (juce::Graphics& g, int x, int y, int w, int h, float pos,
                           float start, float end, juce::Slider& slider) override
    {
        const auto area = juce::Rectangle<int> (x, y, w, h).toFloat();
        const float r = juce::jmin (area.getWidth(), area.getHeight()) * 0.5f - 4.0f;
        const auto c = area.getCentre();
        const float angle = start + pos * (end - start);
        const bool bipolar = slider.getMinimum() < 0.0 && slider.getMaximum() > 0.0;
        const float zero = bipolar ? start + (float) slider.valueToProportionOfLength (0.0) * (end - start) : start;
        const juce::PathStrokeType stroke (4.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded);
        juce::Path track, fill;
        track.addCentredArc (c.x, c.y, r, r, 0.0f, start, end, true);
        fill.addCentredArc (c.x, c.y, r, r, 0.0f, juce::jmin (zero, angle), juce::jmax (zero, angle), true);
        g.setColour (theme::line);
        g.strokePath (track, stroke);
        const auto colour = slider.findColour (juce::Slider::rotarySliderFillColourId);
        g.setColour (colour);
        g.strokePath (fill, stroke);
        const float body = r - 6.0f;
        g.setGradientFill (juce::ColourGradient (juce::Colour (0xff35405a), c.x, c.y - body,
                                                 juce::Colour (0xff111620), c.x, c.y + body, false));
        g.fillEllipse (c.x - body, c.y - body, body * 2.0f, body * 2.0f);
        g.setColour (slider.isMouseOverOrDragging() ? colour : theme::text);
        g.drawLine ({ c.getPointOnCircumference (body * 0.35f, angle),
                      c.getPointOnCircumference (body * 0.88f, angle) }, 2.5f);
    }

    void drawButtonBackground (juce::Graphics& g, juce::Button& button, const juce::Colour&, bool over, bool down) override
    {
        const auto area = button.getLocalBounds().toFloat().reduced (1.0f);
        const bool primary = (bool) button.getProperties()["primary"];
        const bool on = button.getToggleState();
        if (primary)
            g.setGradientFill (juce::ColourGradient (theme::accent, area.getX(), 0.0f, theme::blue, area.getRight(), 0.0f, false));
        else
            g.setColour (on ? theme::warm : theme::raised.brighter (down ? 0.2f : over ? 0.1f : 0.0f));
        g.fillRoundedRectangle (area, 8.0f);
        g.setColour (over ? theme::text.withAlpha (0.6f) : theme::line);
        g.drawRoundedRectangle (area, 8.0f, 1.0f);
    }

    juce::Font getTextButtonFont (juce::TextButton&, int) override { return theme::font (14.0f, true); }
    juce::Font getComboBoxFont (juce::ComboBox&) override { return theme::font (14.0f, true); }

    void drawComboBox (juce::Graphics& g, int w, int h, bool, int, int, int, int, juce::ComboBox&) override
    {
        const juce::Rectangle<float> area (1.0f, 1.0f, (float) w - 2.0f, (float) h - 2.0f);
        g.setColour (theme::raised);
        g.fillRoundedRectangle (area, 8.0f);
        g.setColour (theme::line);
        g.drawRoundedRectangle (area, 8.0f, 1.0f);
        juce::Path arrow;
        const float x = (float) w - 17.0f, y = (float) h * 0.5f;
        arrow.addTriangle (x - 4.0f, y - 2.0f, x + 4.0f, y - 2.0f, x, y + 3.0f);
        g.setColour (theme::accent);
        g.fillPath (arrow);
    }
};

// Live spectrum with the EQ curve. Drag dots to set frequency and gain, scroll to set Q, double-click to turn a band on or off.
class Analyzer : public juce::Component
{
public:
    explicit Analyzer (MasterProcessor& p) : proc (p) { levels.fill (0.0f); }

    void update()
    {
        for (auto& v : levels) v *= 0.86f;
        if (proc.spectrumReady)
        {
            std::fill (data.begin(), data.end(), 0.0f);
            std::copy (proc.spectrum, proc.spectrum + MasterProcessor::fftSize, data.begin());
            proc.spectrumReady = false;
            window.multiplyWithWindowingTable (data.data(), (size_t) MasterProcessor::fftSize);
            fft.performFrequencyOnlyForwardTransform (data.data());
            for (int i = 0; i < points; ++i)
            {
                const double f = frequencyAt ((float) i / (points - 1));
                const double bin = juce::jlimit (0.0, MasterProcessor::fftSize / 2 - 2.0, f * MasterProcessor::fftSize / proc.rate);
                const int k = (int) bin;
                const float m = data[(size_t) k] + (float) (bin - k) * (data[(size_t) k + 1] - data[(size_t) k]);
                const float db = juce::Decibels::gainToDecibels (m * 4.0f / MasterProcessor::fftSize, -90.0f)
                               + 3.0f * (float) std::log2 (f / 1000.0);   // gentle display tilt
                levels[(size_t) i] = juce::jmax (levels[(size_t) i], juce::jlimit (0.0f, 1.0f, (db + 84.0f) / 78.0f));
            }
        }
        repaint();
    }

    std::function<void (int)> onSelect;
    int selected = 1;

    void paint (juce::Graphics& g) override
    {
        const auto w = (float) getWidth(), h = (float) getHeight();
        g.setColour (theme::panel);
        g.fillRoundedRectangle (getLocalBounds().toFloat(), 12.0f);
        g.setFont (theme::font (11.0f));
        const int marks[] = { 50, 100, 200, 500, 1000, 2000, 5000, 10000 };
        for (int f : marks)
        {
            const float x = xFor (f);
            g.setColour (theme::line.withAlpha (0.7f));
            g.drawVerticalLine ((int) x, 8.0f, h - 20.0f);
            g.setColour (theme::dim);
            g.drawText (f >= 1000 ? juce::String (f / 1000) + "k" : juce::String (f), (int) x - 20, (int) h - 18, 40, 14, juce::Justification::centred);
        }
        for (int db = -12; db <= 12; db += 6)
        {
            g.setColour (theme::line.withAlpha (db == 0 ? 1.0f : 0.5f));
            g.drawHorizontalLine ((int) yFor ((float) db), 8.0f, w - 8.0f);
            g.setColour (theme::dim);
            g.drawText (juce::String (db), 6, (int) yFor ((float) db) - 14, 30, 12, juce::Justification::centredLeft);
        }
        juce::Path wave;
        wave.startNewSubPath (0.0f, h - 20.0f);
        for (int i = 0; i < points; ++i)
            wave.lineTo (w * (float) i / (points - 1), h - 20.0f - levels[(size_t) i] * (h - 36.0f));
        wave.lineTo (w, h - 20.0f);
        wave.closeSubPath();
        g.setGradientFill (juce::ColourGradient (theme::blue.withAlpha (0.55f), 0.0f, 0.0f,
                                                 theme::blue.withAlpha (0.05f), 0.0f, h, false));
        g.fillPath (wave);

        const float strength = proc.value ("strength");
        juce::IIRCoefficients c[numEq];
        bool on[numEq];
        for (int b = 0; b < numEq; ++b)
        {
            auto e = proc.eqSettings (b);
            e.gain *= strength;
            on[b] = e.on;
            c[b] = eqCoefficients (e, proc.rate);
        }
        juce::Path curve;
        for (int i = 0; i < points; ++i)
        {
            const float p = (float) i / (points - 1);
            const auto z = std::polar (1.0, -juce::MathConstants<double>::twoPi * frequencyAt (p) / proc.rate);
            double magnitude = 1.0;
            for (int b = 0; b < numEq; ++b)
            {
                if (! on[b]) continue;
                const auto& k = c[b];
                const auto top = (double) k.coefficients[0] + (double) k.coefficients[1] * z + (double) k.coefficients[2] * z * z;
                const auto bottom = 1.0 + (double) k.coefficients[3] * z + (double) k.coefficients[4] * z * z;
                magnitude *= std::abs (top / bottom);
            }
            const float y = juce::jlimit (4.0f, h - 20.0f, yFor ((float) juce::Decibels::gainToDecibels (magnitude)));
            if (i == 0) curve.startNewSubPath (0.0f, y); else curve.lineTo (p * w, y);
        }
        g.setColour (theme::accent);
        g.strokePath (curve, juce::PathStrokeType (2.5f));

        g.setFont (theme::font (11.0f, true));
        for (int b = 0; b < numEq; ++b)
        {
            const auto point = node (b);
            g.setColour (b == selected ? theme::warm : on[b] ? theme::accent : theme::dim.withAlpha (0.5f));
            g.fillEllipse (point.x - 9.0f, point.y - 9.0f, 18.0f, 18.0f);
            g.setColour (theme::back);
            g.drawText (juce::String (b + 1), (int) point.x - 9, (int) point.y - 9, 18, 18, juce::Justification::centred);
        }
    }

    void mouseDown (const juce::MouseEvent& e) override
    {
        dragging = nearest (e.position);
        if (dragging < 0) return;
        select (dragging);
        proc.undo.beginNewTransaction();
        for (auto* what : { "freq", "gain" }) proc.params.getParameter (eqId (dragging, what))->beginChangeGesture();
    }
    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (dragging < 0) return;
        const float f = (float) frequencyAt (juce::jlimit (0.0f, 1.0f, e.position.x / (float) getWidth()));
        move (eqId (dragging, "freq"), f);
        const int type = proc.eqSettings (dragging).type;
        if (type != lowCutType && type != highCutType)
            move (eqId (dragging, "gain"), juce::jlimit (-12.0f, 12.0f, (centre() - e.position.y) / scale()));
    }
    void mouseUp (const juce::MouseEvent&) override
    {
        if (dragging >= 0)
            for (auto* what : { "freq", "gain" }) proc.params.getParameter (eqId (dragging, what))->endChangeGesture();
        dragging = -1;
    }
    void mouseDoubleClick (const juce::MouseEvent& e) override
    {
        const int b = nearest (e.position);
        if (b >= 0) proc.set (eqId (b, "on"), proc.eqSettings (b).on ? 0.0f : 1.0f);
    }
    void mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel) override
    {
        proc.set (eqId (selected, "q"), juce::jlimit (0.2f, 8.0f, proc.eqSettings (selected).q * std::pow (2.0f, wheel.deltaY)));
    }
    void select (int b) { selected = b; if (onSelect) onSelect (b); }

private:
    static constexpr int points = 300;
    static double frequencyAt (float p) { return 20.0 * std::pow (1000.0, (double) p); }
    float xFor (double f) const { return (float) (std::log (f / 20.0) / std::log (1000.0)) * (float) getWidth(); }
    float centre() const { return (float) getHeight() * 0.47f; }
    float scale() const { return (float) getHeight() * 0.03f; }
    float yFor (float db) const { return centre() - db * scale(); }
    juce::Point<float> node (int b) const
    {
        const auto e = proc.eqSettings (b);
        const bool isCut = e.type == lowCutType || e.type == highCutType;
        return { juce::jlimit (9.0f, (float) getWidth() - 9.0f, xFor (e.freq)), yFor (isCut ? 0.0f : e.gain) };
    }
    int nearest (juce::Point<float> p) const
    {
        if (node (selected).getDistanceFrom (p) < 14.0f) return selected;
        for (int b = 0; b < numEq; ++b) if (node (b).getDistanceFrom (p) < 14.0f) return b;
        return -1;
    }
    void move (const juce::String& id, float v)
    {
        auto* p = proc.params.getParameter (id);
        p->setValueNotifyingHost (p->convertTo0to1 (v));
    }

    MasterProcessor& proc;
    juce::dsp::FFT fft { 11 };
    juce::dsp::WindowingFunction<float> window { (size_t) MasterProcessor::fftSize, juce::dsp::WindowingFunction<float>::hann, false };
    std::array<float, MasterProcessor::fftSize * 2> data {};
    std::array<float, points> levels {};
    int dragging = -1;
};

class Knob : public juce::Component
{
public:
    Knob() 
    {
        slider.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
        slider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 76, 18);
        slider.setColour (juce::Slider::rotarySliderFillColourId, theme::accent);
        addAndMakeVisible (slider);
    }
    void bind (MasterProcessor& p, const juce::String& id, const juce::String& title)
    {
        attachment.reset();
        name = title;
        attachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.params, id, slider);
        const bool percent = id == "sat" || id == "width" || id == "harsh" || id == "strength";
        juce::String unit = " dB";
        if (id.endsWith ("freq") || id.startsWith ("x")) unit = " Hz";
        if (id.endsWith ("att") || id.endsWith ("rel")) unit = " ms";
        if (id.endsWith ("ratio")) unit = ":1";
        if (id.endsWith ("q")) unit = "";
        if (id == "target") unit = " LUFS";
        slider.textFromValueFunction = [percent, unit] (double v)
        {
            if (percent) return juce::String (juce::roundToInt (v * 100.0)) + "%";
            return juce::String (v, unit == " Hz" ? 0 : 1) + unit;
        };
        slider.valueFromTextFunction = [percent] (const juce::String& t) { return percent ? t.getDoubleValue() / 100.0 : t.getDoubleValue(); };
        slider.updateText();
        repaint();
    }
    void paint (juce::Graphics& g) override
    {
        g.setColour (theme::dim);
        g.setFont (theme::font (11.0f, true));
        g.drawText (name, 0, 0, getWidth(), 14, juce::Justification::centred);
    }
    void resized() override { slider.setBounds (0, 14, getWidth(), getHeight() - 14); }
    juce::Slider slider;
private:
    juce::String name;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> attachment;
};

// Laid out at 1100 x 720 and scaled to the window
class MasterPanel : public juce::Component, public juce::FileDragAndDropTarget, private juce::Timer
{
public:
    explicit MasterPanel (MasterProcessor& p) : proc (p), analyzer (p)
    {
        addAndMakeVisible (analyzer);
        analyzer.onSelect = [this] (int b) { bindEq (b); };

        presets.addItemList (presetNames, 1);
        presets.setTextWhenNothingSelected ("Presets");
        presets.onChange = [this] { if (presets.getSelectedId() > 0) proc.loadPreset (presets.getSelectedId() - 1); };
        addAndMakeVisible (presets);
        addChoice (style, "style", styleAttach);

        for (auto* b : { &save, &open, &undoButton, &redoButton, &slotA, &slotB, &copy, &refLoad, &refClear, &useRef,
                         &master, &match, &bypass, &reset, &tabEq, &tabDyn, &tabOut })
            addAndMakeVisible (b);
        master.getProperties().set ("primary", true);
        master.setColour (juce::TextButton::textColourOffId, theme::back);
        master.onClick = [this]
        {
            if (proc.job == MasterProcessor::loadingRef || proc.job == MasterProcessor::loadedRef) return;
            if (proc.job == MasterProcessor::listening) proc.stopListening();
            else { message = ""; proc.startListening(); }
        };
        reset.onClick = [this] { proc.resetMeters = true; };
        undoButton.onClick = [this] { proc.undo.undo(); };
        redoButton.onClick = [this] { proc.undo.redo(); };
        slotA.onClick = [this] { proc.switchSlot (0); };
        slotB.onClick = [this] { proc.switchSlot (1); };
        copy.onClick = [this] { proc.copyToOtherSlot(); message = "Copied these settings to the other slot."; };
        save.onClick = [this] { choose (true, "*.xml"); };
        open.onClick = [this] { choose (false, "*.xml"); };
        refLoad.onClick = [this] { choose (false, "*.wav;*.aif;*.aiff;*.flac;*.mp3;*.ogg"); };
        refClear.onClick = [this] { proc.reference = {}; message = "Reference removed."; };
        attachToggle (useRef, "useref", useRefAttach);
        attachToggle (match, "match", matchAttach);
        attachToggle (bypass, "bypass", bypassAttach);

        int page = 0;
        for (auto* b : { &tabEq, &tabDyn, &tabOut })
        {
            b->setClickingTogglesState (true);
            b->setRadioGroupId (1);
            b->setColour (juce::TextButton::textColourOnId, theme::back);
            b->onClick = [this, page] { showPage (page); };
            ++page;
        }
        for (auto& pg : pages) addChildComponent (pg);

        // EQ page
        for (int b = 0; b < numEq; ++b)
        {
            auto& button = bandButtons[b];
            button.setButtonText (juce::String (b + 1));
            button.onClick = [this, b] { analyzer.select (b); };
            pages[0].addAndMakeVisible (button);
            button.setBounds (16 + b * 44, 12, 38, 28);
        }
        for (auto* c : { &eqType, &eqChannel }) pages[0].addAndMakeVisible (c);
        pages[0].addAndMakeVisible (eqOn);
        eqOn.setClickingTogglesState (true);
        eqOn.setColour (juce::TextButton::textColourOnId, theme::back);
        eqType.setBounds (16, 70, 160, 32);
        eqChannel.setBounds (16, 114, 160, 32);
        eqOn.setBounds (192, 70, 110, 32);
        for (int i = 0; i < 3; ++i) { pages[0].addAndMakeVisible (eqKnobs[i]); eqKnobs[i].setBounds (360 + i * 130, 40, 110, 125); }
        bindEq (1);

        // dynamics page: three bands plus crossovers and de-harsh
        const char* fields[] = { "thr", "ratio", "att", "rel", "makeup" };
        const char* titles[] = { "THRESH", "RATIO", "ATTACK", "RELEASE", "MAKEUP" };
        for (int b = 0; b < 3; ++b)
            for (int k = 0; k < 5; ++k)
                addKnob (pages[1], bandId (b, fields[k]), titles[k], { 60 + k * 100, 2 + b * 70, 96, 70 }, true);
        addKnob (pages[1], "xlow", "LOW SPLIT", { 570, 8, 100, 100 });
        addKnob (pages[1], "xhigh", "HIGH SPLIT", { 570, 120, 100, 100 });
        addKnob (pages[1], "harsh", "DE-HARSH", { 690, 8, 110, 100 });
        addKnob (pages[1], "harshthr", "HARSH THR", { 690, 120, 110, 100 });

        // output page
        const char* ids[] = { "input", "width", "sat", "target", "gain", "ceiling" };
        const char* names[] = { "INPUT", "WIDTH", "DRIVE", "TARGET", "MAXIMIZE", "CEILING" };
        for (int i = 0; i < 6; ++i) addKnob (pages[2], ids[i], names[i], { 16 + i * 134, 30, 124, 135 });
        pages[2].addAndMakeVisible (mono);
        attachToggle (mono, "mono", monoAttach);
        mono.setBounds (150, 180, 124, 30);

        addAndMakeVisible (strength);
        strength.bind (proc, "strength", "STRENGTH");
        strength.slider.setColour (juce::Slider::rotarySliderFillColourId, theme::warm);

        tabEq.setToggleState (true, juce::dontSendNotification);
        showPage (0);
        setSize (1100, 720);
        startTimerHz (30);
    }

    bool isInterestedInFileDrag (const juce::StringArray& files) override { return files.size() == 1; }
    void filesDropped (const juce::StringArray& files, int, int) override { useReference (juce::File (files[0])); }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (theme::back);
        g.setFont (theme::font (24.0f, true));
        g.setColour (theme::text);
        g.drawText ("MASTER", 16, 10, 110, 28, juce::Justification::centredLeft);
        g.setColour (theme::accent);
        g.drawText ("LAB", 124, 10, 60, 28, juce::Justification::centredLeft);

        g.setColour (theme::dim);
        g.setFont (theme::font (12.0f));
        g.drawText (proc.reference.loaded ? "Reference: " + proc.reference.name + "  (" + juce::String (proc.reference.lufs, 1) + " LUFS)"
                                          : juce::String ("No reference loaded. Load one or drop an audio file here."),
                    420, 54, 410, 30, juce::Justification::centredLeft);
        g.setColour (proc.job == MasterProcessor::listening ? theme::warm : theme::accent);
        g.setFont (theme::font (13.0f, true));
        g.drawText (status(), 16, 92, 1068, 20, juce::Justification::centredLeft);

        g.setColour (theme::panel);
        g.fillRoundedRectangle (860.0f, 118.0f, 224.0f, 330.0f, 12.0f);
        g.fillRoundedRectangle (16.0f, 496.0f, 828.0f, 214.0f, 12.0f);
        g.fillRoundedRectangle (860.0f, 456.0f, 224.0f, 254.0f, 12.0f);
        g.setColour (theme::dim);
        g.setFont (theme::font (11.0f, true));
        g.drawText ("LOUDNESS", 874, 126, 120, 16, juce::Justification::centredLeft);
        g.setColour (theme::text);
        g.setFont (theme::font (40.0f, true));
        g.drawText (number (proc.integrated), 860, 148, 224, 44, juce::Justification::centred);
        g.setColour (theme::dim);
        g.setFont (theme::font (11.0f));
        g.drawText ("LUFS INTEGRATED", 860, 192, 224, 14, juce::Justification::centred);
        row (g, 214, "Short-term", number (proc.shortTerm), theme::text);
        row (g, 232, "Momentary", number (proc.momentary), theme::text);
        const float peak = juce::Decibels::gainToDecibels (proc.truePeak.load());
        row (g, 250, "True peak (est.)", number (peak) + " dB", peak > proc.value ("ceiling") + 0.1f ? theme::red : theme::text);
        g.setColour (theme::dim);
        g.setFont (theme::font (11.0f, true));
        g.drawText ("GAIN REDUCTION", 874, 280, 200, 14, juce::Justification::centredLeft);
        const char* names[] = { "LOW", "MID", "HIGH", "HARSH", "LIMIT" };
        for (int b = 0; b < 5; ++b)
        {
            const float x = 876.0f + (float) b * 40.0f;
            g.setColour (theme::back);
            g.fillRoundedRectangle (x, 300.0f, 30.0f, 122.0f, 5.0f);
            g.setColour (b == 4 ? theme::warm : theme::accent);
            g.fillRoundedRectangle (x, 300.0f, 30.0f, juce::jlimit (0.0f, 122.0f, shown[b] * 10.0f), 5.0f);
            g.setColour (theme::dim);
            g.setFont (theme::font (9.0f));
            g.drawText (names[b], (int) x - 5, 426, 40, 14, juce::Justification::centred);
        }
    }

    void resized() override
    {
        presets.setBounds (200, 10, 170, 30);
        save.setBounds (378, 10, 60, 30);
        open.setBounds (444, 10, 60, 30);
        undoButton.setBounds (530, 10, 60, 30);
        redoButton.setBounds (596, 10, 60, 30);
        slotA.setBounds (682, 10, 36, 30);
        slotB.setBounds (724, 10, 36, 30);
        copy.setBounds (766, 10, 86, 30);
        match.setBounds (880, 10, 118, 30);
        bypass.setBounds (1004, 10, 80, 30);
        style.setBounds (16, 52, 130, 34);
        master.setBounds (154, 52, 250, 34);
        refLoad.setBounds (838, 54, 106, 30);
        useRef.setBounds (950, 54, 70, 30);
        refClear.setBounds (1026, 54, 58, 30);
        analyzer.setBounds (16, 118, 828, 330);
        reset.setBounds (1008, 124, 66, 20);
        tabEq.setBounds (16, 456, 130, 32);
        tabDyn.setBounds (152, 456, 130, 32);
        tabOut.setBounds (288, 456, 160, 32);
        for (auto& pg : pages) pg.setBounds (16, 496, 828, 214);
        strength.setBounds (902, 492, 140, 170);
    }

private:
    struct Page : juce::Component
    {
        juce::StringArray rows;
        void paint (juce::Graphics& g) override
        {
            g.setColour (theme::accent);
            g.setFont (theme::font (12.0f, true));
            for (int i = 0; i < rows.size(); ++i) g.drawText (rows[i], 8, 2 + i * 70, 52, 70, juce::Justification::centredLeft);
        }
    };

    void addKnob (Page& page, const juce::String& id, const juce::String& title, juce::Rectangle<int> bounds, bool compact = false)
    {
        auto* k = knobs.add (new Knob());
        if (compact) k->slider.setTextBoxStyle (juce::Slider::TextBoxRight, false, 52, 18);
        if (compact) page.rows = { "LOW", "MID", "HIGH" };
        page.addAndMakeVisible (k);
        k->bind (proc, id, title);
        k->setBounds (bounds);
    }

    void addChoice (juce::ComboBox& box, const juce::String& id,
                    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment>& a)
    {
        a.reset();
        box.clear (juce::dontSendNotification);
        box.addItemList (proc.params.getParameter (id)->getAllValueStrings(), 1);
        if (box.getParentComponent() == nullptr) addAndMakeVisible (box);
        a = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment> (proc.params, id, box);
    }

    void bindEq (int b)
    {
        addChoice (eqType, eqId (b, "type"), typeAttach);
        addChoice (eqChannel, eqId (b, "chan"), channelAttach);
        eqOnAttach.reset();
        eqOnAttach = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment> (proc.params, eqId (b, "on"), eqOn);
        eqKnobs[0].bind (proc, eqId (b, "freq"), "FREQUENCY");
        eqKnobs[1].bind (proc, eqId (b, "gain"), "GAIN");
        eqKnobs[2].bind (proc, eqId (b, "q"), "Q");
        for (int i = 0; i < numEq; ++i) bandButtons[i].setToggleState (i == b, juce::dontSendNotification);
        analyzer.selected = b;
    }

    void showPage (int p) { for (int i = 0; i < 3; ++i) pages[i].setVisible (i == p); }

    void useReference (const juce::File& file)
    {
        if (proc.startReferenceLoad (file))
            message = "Loading reference...";
        else
            message = "Please wait for the current job to finish, then try again.";
    }

    void choose (bool saving, const juce::String& pattern)
    {
        const bool audio = pattern.contains ("wav");
        chooser = std::make_unique<juce::FileChooser> (audio ? "Choose a reference song" : "Preset",
                      juce::File::getSpecialLocation (audio ? juce::File::userMusicDirectory : juce::File::userDocumentsDirectory), pattern);
        const int flags = juce::FileBrowserComponent::canSelectFiles
                        | (saving ? juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::warnAboutOverwriting
                                  : juce::FileBrowserComponent::openMode);
        juce::Component::SafePointer<MasterPanel> safe (this);
        chooser->launchAsync (flags, [safe, saving, audio] (const juce::FileChooser& fc)
        {
            const auto file = fc.getResult();
            if (safe == nullptr || file == juce::File()) return;
            if (audio) safe->useReference (file);
            else if (saving) safe->message = safe->proc.savePreset (file.withFileExtension ("xml")) ? "Preset saved." : "Could not save the preset.";
            else safe->message = safe->proc.openPreset (file) ? "Preset loaded." : "That is not a Master Lab preset.";
        });
    }

    static void row (juce::Graphics& g, int y, const char* name, const juce::String& v, juce::Colour colour)
    {
        g.setFont (theme::font (13.0f));
        g.setColour (theme::dim);
        g.drawText (name, 874, y, 130, 18, juce::Justification::centredLeft);
        g.setColour (colour);
        g.drawText (v, 964, y, 108, 18, juce::Justification::centredRight);
    }
    static juce::String number (float v) { return v <= -99.0f ? juce::String ("--") : juce::String (v, 1); }

    juce::String status() const
    {
        if (proc.job == MasterProcessor::listening)
            return "Listening " + juce::String (proc.position.load() / proc.rate, 1) + " / 15 s  -  play the loudest part of your song";
        if (proc.job == MasterProcessor::analysing || proc.job == MasterProcessor::ready) return "Analysing...";
        if (proc.job == MasterProcessor::loadingRef || proc.job == MasterProcessor::loadedRef) return "Analysing reference...";
        if (proc.value ("bypass") > 0.5f) return "BYPASS: you are hearing the original";
        return message;
    }

    void attachToggle (juce::TextButton& b, const char* id, std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment>& a)
    {
        b.setClickingTogglesState (true);
        b.setColour (juce::TextButton::textColourOnId, theme::back);
        a = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment> (proc.params, id, b);
    }

    void timerCallback() override
    {
        if (proc.job == MasterProcessor::loadedRef)
        {
            proc.finishReferenceLoad();
            message = proc.referenceOk ? "Reference loaded. Click AUTO MASTER to match it."
                                       : "Could not use that file. Try a WAV of at least 3 seconds.";
        }
        if (proc.job == MasterProcessor::ready)
        {
            if (proc.position.load() < (int) (proc.rate * 3.0))
            {
                proc.job = MasterProcessor::idle;
                message = "Need at least 3 seconds of audio. Try again.";
            }
            else
                proc.startAnalysis();
        }
        if (proc.job == MasterProcessor::finished)
        {
            if (proc.lufsBefore < -60.0f)
            {
                proc.job = MasterProcessor::idle;
                message = "The audio is too quiet to analyse.";
            }
            else
            {
                proc.apply();
                message = "Done: " + juce::String (proc.lufsBefore, 1) + " LUFS in, about "
                        + juce::String (proc.lufsAfter, 1) + " LUFS out. Replay your song to check it.";
                if (proc.sourcePeakDb > -0.1f)
                    message += " Warning: the source is clipping, so lower its level before mastering.";
            }
        }
        // each mouse action becomes one undo step
        const bool down = juce::ModifierKeys::currentModifiers.isAnyMouseButtonDown();
        if (down && ! mouseWasDown) proc.undo.beginNewTransaction();
        mouseWasDown = down;
        for (int b = 0; b < 5; ++b) shown[b] = juce::jmax (proc.reduction[b].exchange (0.0f), shown[b] * 0.85f);
        master.setButtonText (proc.job == MasterProcessor::listening ? "STOP AND MASTER" : "AUTO MASTER");
        slotA.setToggleState (proc.slot == 0, juce::dontSendNotification);
        slotB.setToggleState (proc.slot == 1, juce::dontSendNotification);
        analyzer.update();
        repaint();
    }

    MasterProcessor& proc;
    Analyzer analyzer;
    juce::ComboBox presets, style, eqType, eqChannel;
    juce::TextButton save { "SAVE" }, open { "OPEN" }, undoButton { "UNDO" }, redoButton { "REDO" }, slotA { "A" }, slotB { "B" },
                     copy { "COPY A/B" }, refLoad { "LOAD REF" }, refClear { "CLEAR" }, useRef { "USE REF" },
                     master { "AUTO MASTER" }, match { "LEVEL MATCH" }, bypass { "BYPASS" }, reset { "RESET" },
                     tabEq { "EQUALIZER" }, tabDyn { "DYNAMICS" }, tabOut { "STEREO + OUTPUT" }, mono { "MONO BASS" }, eqOn { "BAND ON" };
    juce::TextButton bandButtons[numEq];
    Page pages[3];
    Knob eqKnobs[3], strength;
    juce::OwnedArray<Knob> knobs;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> styleAttach, typeAttach, channelAttach;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> useRefAttach, matchAttach, bypassAttach, monoAttach, eqOnAttach;
    std::unique_ptr<juce::FileChooser> chooser;
    juce::String message { "Choose a style or load a reference, click AUTO MASTER, then play your song" };
    float shown[5] = { 0, 0, 0, 0, 0 };
    bool mouseWasDown = false;
};

class MasterEditor : public juce::AudioProcessorEditor
{
public:
    explicit MasterEditor (MasterProcessor& p) : AudioProcessorEditor (p), panel (p)
    {
        setLookAndFeel (&look);
        addAndMakeVisible (panel);
        panel.sendLookAndFeelChange();
        setResizable (true, true);
        setResizeLimits (825, 540, 1925, 1260);
        getConstrainer()->setFixedAspectRatio (1100.0 / 720.0);
        setSize (1100, 720);
    }
    ~MasterEditor() override { setLookAndFeel (nullptr); }
    void resized() override { panel.setTransform (juce::AffineTransform::scale ((float) getWidth() / 1100.0f)); }

private:
    MasterLook look;
    MasterPanel panel;
};

juce::AudioProcessorEditor* MasterProcessor::createEditor() { return new MasterEditor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new MasterProcessor(); }
