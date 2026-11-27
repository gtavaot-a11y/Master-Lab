#include <JuceHeader.h>

struct Settings { float low = 0, mid = 0, high = 0, threshold = -18, ratio = 2, gain = 0, ceiling = -1; };

// EQ -> stereo-linked compressor -> gain -> lookahead limiter
class Chain
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate;
        size = juce::jmax (8, (int) (sr * 0.003));
        delay[0].assign ((size_t) size, 0.0f);
        delay[1].assign ((size_t) size, 0.0f);
        wanted.assign ((size_t) size, 1.0f);
        held.assign ((size_t) size, 1.0f);
        for (auto& channel : eq) for (auto& f : channel) f.reset();
        index = 0;
        heldSum = (double) size;
        envelope = 0.0f;
        last = 1.0f;
    }

    int latency() const { return size - 1; }

    void process (juce::AudioBuffer<float>& buffer, const Settings& s)
    {
        const auto lowC  = juce::IIRCoefficients::makeLowShelf (sr, 120.0, 0.707, juce::Decibels::decibelsToGain (s.low));
        const auto midC  = juce::IIRCoefficients::makePeakFilter (sr, 1000.0, 0.7, juce::Decibels::decibelsToGain (s.mid));
        const auto highC = juce::IIRCoefficients::makeHighShelf (sr, juce::jmin (6000.0, sr * 0.4), 0.707,
                                                                 juce::Decibels::decibelsToGain (s.high));
        for (auto& channel : eq)
        {
            channel[0].setCoefficients (lowC);
            channel[1].setCoefficients (midC);
            channel[2].setCoefficients (highC);
        }
        const float attack  = (float) std::exp (-1.0 / (sr * 0.020));
        const float release = (float) std::exp (-1.0 / (sr * 0.200));
        const float recover = (float) (1.0 - std::exp (-1.0 / (sr * 0.080)));
        const float ceiling = juce::Decibels::decibelsToGain (s.ceiling);
        const float makeup  = juce::Decibels::decibelsToGain (s.gain);
        auto* left = buffer.getWritePointer (0);
        auto* right = buffer.getWritePointer (1);

        for (int i = 0; i < buffer.getNumSamples(); ++i)
        {
            float x[2] = { left[i], right[i] };
            for (int c = 0; c < 2; ++c)
                for (auto& f : eq[c]) x[c] = f.processSingleSampleRaw (x[c]);

            const float level = juce::jmax (std::abs (x[0]), std::abs (x[1]));
            const float k = level > envelope ? attack : release;
            envelope = k * envelope + (1.0f - k) * level;
            const float over = juce::Decibels::gainToDecibels (envelope) - s.threshold;
            const float comp = over > 0.0f ? juce::Decibels::decibelsToGain (-over * (1.0f - 1.0f / s.ratio)) : 1.0f;
            for (auto& v : x) v *= comp * makeup;

            const float peak = juce::jmax (std::abs (x[0]), std::abs (x[1]));
            wanted[(size_t) index] = peak > ceiling ? ceiling / peak : 1.0f;
            const float lowest = *std::min_element (wanted.begin(), wanted.end());
            last = juce::jmin (lowest, last + (1.0f - last) * recover);
            heldSum += (double) last - (double) held[(size_t) index];
            held[(size_t) index] = last;
            const float limit = (float) (heldSum / size);

            delay[0][(size_t) index] = x[0];
            delay[1][(size_t) index] = x[1];
            index = (index + 1) % size;
            left[i]  = juce::jlimit (-ceiling, ceiling, delay[0][(size_t) index] * limit);
            right[i] = juce::jlimit (-ceiling, ceiling, delay[1][(size_t) index] * limit);
        }
    }

private:
    double sr = 44100.0, heldSum = 0.0;
    int size = 8, index = 0;
    float envelope = 0.0f, last = 1.0f;
    juce::IIRFilter eq[2][3];
    std::vector<float> delay[2], wanted, held;
};

// Gated loudness, close to the ITU-R BS.1770 method
static double loudness (const juce::AudioBuffer<float>& input, double sr)
{
    juce::AudioBuffer<float> k;
    k.makeCopyOf (input);
    for (int c = 0; c < 2; ++c)
    {
        juce::IIRFilter shelf, highPass;
        shelf.setCoefficients (juce::IIRCoefficients::makeHighShelf (sr, 1500.0, 0.707, juce::Decibels::decibelsToGain (4.0f)));
        highPass.setCoefficients (juce::IIRCoefficients::makeHighPass (sr, 38.0, 0.5));
        shelf.processSamples (k.getWritePointer (c), k.getNumSamples());
        highPass.processSamples (k.getWritePointer (c), k.getNumSamples());
    }
    const int block = (int) (sr * 0.4), hop = (int) (sr * 0.1);
    std::vector<double> powers;
    for (int start = 0; start + block <= k.getNumSamples(); start += hop)
    {
        double p = 0.0;
        for (int c = 0; c < 2; ++c)
        {
            const double rms = k.getRMSLevel (c, start, block);
            p += rms * rms;
        }
        powers.push_back (p);
    }
    auto gated = [&powers] (double gate)
    {
        double sum = 0.0;
        int count = 0;
        for (auto p : powers) if (p > gate) { sum += p; ++count; }
        return count > 0 ? sum / count : 0.0;
    };
    const double absolute = std::pow (10.0, (-70.0 + 0.691) / 10.0);
    const double mean = gated (juce::jmax (absolute, gated (absolute) * 0.1));
    return mean > 0.0 ? -0.691 + 10.0 * std::log10 (mean) : -100.0;
}

static float bandLevel (const juce::AudioBuffer<float>& input, double sr, double from, double to)
{
    double sum = 0.0;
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
        sum += rms * rms;
    }
    return (float) (10.0 * std::log10 (sum + 1.0e-12));
}

class MasterProcessor : public juce::AudioProcessor
{
public:
    juce::AudioProcessorValueTreeState params;
    std::atomic<bool> listening { false }, analyseNow { false };
    std::atomic<int> position { 0 };
    std::atomic<float> outputPeak { 0.0f };
    double rate = 44100.0;

    MasterProcessor()
        : AudioProcessor (BusesProperties().withInput ("In", juce::AudioChannelSet::stereo(), true)
                                           .withOutput ("Out", juce::AudioChannelSet::stereo(), true)),
          params (*this, nullptr, "params", layout()) {}

    static juce::AudioProcessorValueTreeState::ParameterLayout layout()
    {
        juce::AudioProcessorValueTreeState::ParameterLayout l;
        auto knob = [&l] (const char* id, const char* name, float lo, float hi, float def)
        {
            l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { id, 1 }, name,
                       juce::NormalisableRange<float> (lo, hi, 0.1f), def));
        };
        l.add (std::make_unique<juce::AudioParameterChoice> (juce::ParameterID { "style", 1 }, "Style",
                   juce::StringArray { "Balanced", "Warm", "Bright", "Loud" }, 0));
        knob ("low", "Low dB", -6, 6, 0);
        knob ("mid", "Mid dB", -6, 6, 0);
        knob ("high", "High dB", -6, 6, 0);
        knob ("threshold", "Comp Threshold", -40, 0, -12);
        knob ("gain", "Gain dB", -12, 24, 0);
        knob ("ceiling", "Ceiling dB", -6, -0.1f, -1);
        l.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { "bypass", 1 }, "Compare (bypass)", false));
        return l;
    }

    float value (const char* id) const { return params.getRawParameterValue (id)->load(); }

    Settings current() const
    {
        Settings s;
        s.low = value ("low");
        s.mid = value ("mid");
        s.high = value ("high");
        s.threshold = value ("threshold");
        s.ratio = value ("style") > 2.5f ? 3.0f : 2.0f;
        s.gain = value ("gain");
        s.ceiling = value ("ceiling");
        return s;
    }

    void prepareToPlay (double sr, int) override
    {
        listening = false;
        analyseNow = false;
        position = 0;
        rate = sr;
        take.setSize (2, (int) (sr * 15.0));
        chain.prepare (sr);
        bypassDelay.setSize (2, chain.latency() + 1);
        bypassDelay.clear();
        bypassIndex = 0;
        setLatencySamples (chain.latency());
    }
    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& b) const override
    {
        return b.getMainOutputChannelSet() == juce::AudioChannelSet::stereo()
            && b.getMainInputChannelSet() == juce::AudioChannelSet::stereo();
    }

    void startListening() { analyseNow = false; position = 0; listening = true; }
    void stopListening()  { if (listening.exchange (false)) analyseNow = true; }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        const int n = buffer.getNumSamples();
        if (listening && buffer.getMagnitude (0, n) > 0.001f)
        {
            const int pos = position.load();
            const int count = juce::jmin (n, take.getNumSamples() - pos);
            for (int c = 0; c < 2; ++c) take.copyFrom (c, pos, buffer, c, 0, count);
            position = pos + count;
            if (pos + count >= take.getNumSamples()) stopListening();
        }

        // the dry signal is delayed to match the limiter, so Compare stays in time
        const bool bypass = value ("bypass") > 0.5f;
        const int length = bypassDelay.getNumSamples();
        int offset = 0;
        while (offset < n)
        {
            float chunk[2][64];
            const int count = juce::jmin (64, n - offset);
            for (int i = 0; i < count; ++i)
            {
                const int next = (bypassIndex + 1) % length;
                for (int c = 0; c < 2; ++c)
                {
                    bypassDelay.setSample (c, bypassIndex, buffer.getSample (c, offset + i));
                    chunk[c][i] = bypassDelay.getSample (c, next);
                }
                bypassIndex = next;
            }
            float* pointers[] = { buffer.getWritePointer (0) + offset, buffer.getWritePointer (1) + offset };
            juce::AudioBuffer<float> view (pointers, 2, count);
            chain.process (view, current());
            if (bypass)
                for (int c = 0; c < 2; ++c) view.copyFrom (c, 0, chunk[c], count);
            offset += count;
        }
        outputPeak = juce::jmax (outputPeak.load(), buffer.getMagnitude (0, n));
    }

    void set (const char* id, float v)
    {
        auto* p = params.getParameter (id);
        p->beginChangeGesture();
        p->setValueNotifyingHost (p->convertTo0to1 (v));
        p->endChangeGesture();
    }

    // Called on the message thread after listening
    juce::String analyse()
    {
        const int n = position.load();
        if (n < (int) (rate * 3.0)) return "Need at least 3 seconds of audio. Try again.";
        juce::AudioBuffer<float> audio (2, n);
        for (int c = 0; c < 2; ++c) audio.copyFrom (c, 0, take, c, 0, n);
        const double before = loudness (audio, rate);
        if (before < -60.0) return "The audio is too quiet to analyse.";

        const int style = (int) value ("style");
        const float lowTarget[]  = { 0.0f, 2.0f, -1.0f, 1.0f };
        const float highTarget[] = { -10.0f, -12.0f, -7.0f, -9.0f };
        const float lufsTarget[] = { -12.0f, -13.0f, -12.0f, -9.0f };
        const float mid = bandLevel (audio, rate, 150.0, 4000.0);
        const float low = bandLevel (audio, rate, 30.0, 150.0) - mid;
        const float high = bandLevel (audio, rate, 4000.0, 16000.0) - mid;

        Settings s;
        s.low = juce::jlimit (-4.0f, 4.0f, 0.5f * (lowTarget[style] - low));
        s.high = juce::jlimit (-4.0f, 4.0f, 0.5f * (highTarget[style] - high));
        s.mid = 0.0f;
        s.threshold = juce::jlimit (-40.0f, 0.0f, juce::Decibels::gainToDecibels (audio.getMagnitude (0, n)) - 8.0f);
        s.ratio = style == 3 ? 3.0f : 2.0f;
        s.ceiling = -1.0f;

        // search for the gain that reaches the loudness target
        float lo = -12.0f, hi = 24.0f;
        double after = before;
        for (int step = 0; step < 8; ++step)
        {
            s.gain = 0.5f * (lo + hi);
            juce::AudioBuffer<float> test;
            test.makeCopyOf (audio);
            Chain offline;
            offline.prepare (rate);
            offline.process (test, s);
            after = loudness (test, rate);
            if (after < lufsTarget[style]) lo = s.gain; else hi = s.gain;
        }

        set ("low", s.low);
        set ("mid", s.mid);
        set ("high", s.high);
        set ("threshold", s.threshold);
        set ("gain", s.gain);
        set ("ceiling", s.ceiling);
        return "Done: " + juce::String (before, 1) + " LUFS in, about " + juce::String (after, 1) + " LUFS out";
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
        if (auto xml = params.copyState().createXml()) copyXmlToBinary (*xml, d);
    }
    void setStateInformation (const void* d, int bytes) override
    {
        if (auto xml = getXmlFromBinary (d, bytes)) params.replaceState (juce::ValueTree::fromXml (*xml));
    }

private:
    Chain chain;
    juce::AudioBuffer<float> take, bypassDelay;
    int bypassIndex = 0;
};

namespace theme
{
    const juce::Colour back { 0xff0d1117 }, panel { 0xff171d27 }, line { 0xff2a3342 },
                       text { 0xffeef2f7 }, dim { 0xff8591a5 }, accent { 0xff35d6b5 };
}

class MasterEditor : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit MasterEditor (MasterProcessor& p) : AudioProcessorEditor (p), proc (p)
    {
        look.setColour (juce::Slider::rotarySliderFillColourId, theme::accent);
        look.setColour (juce::Slider::rotarySliderOutlineColourId, theme::line);
        look.setColour (juce::Slider::thumbColourId, theme::text);
        look.setColour (juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
        look.setColour (juce::TextButton::buttonColourId, theme::accent);
        look.setColour (juce::TextButton::textColourOffId, theme::back);
        look.setColour (juce::ComboBox::backgroundColourId, theme::panel);
        look.setColour (juce::ToggleButton::tickColourId, theme::accent);
        setLookAndFeel (&look);

        style.addItemList (proc.params.getParameter ("style")->getAllValueStrings(), 1);
        addAndMakeVisible (style);
        styleAttach = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment> (proc.params, "style", style);
        addAndMakeVisible (master);
        master.onClick = [this]
        {
            if (proc.listening) proc.stopListening();
            else { message = ""; proc.startListening(); }
        };
        addAndMakeVisible (bypass);
        bypassAttach = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment> (proc.params, "bypass", bypass);

        const char* ids[] = { "low", "mid", "high", "threshold", "gain", "ceiling" };
        for (int i = 0; i < 6; ++i)
        {
            knobs[i].setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
            knobs[i].setTextBoxStyle (juce::Slider::TextBoxBelow, false, 70, 20);
            addAndMakeVisible (knobs[i]);
            attach[i] = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (proc.params, ids[i], knobs[i]);
        }
        setSize (720, 380);
        startTimerHz (15);
    }
    ~MasterEditor() override { setLookAndFeel (nullptr); }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (theme::back);
        g.setColour (theme::text);
        g.setFont (juce::Font (juce::FontOptions (28.0f, juce::Font::bold)));
        g.drawText ("MASTER LAB", 24, 16, 300, 32, juce::Justification::centredLeft);
        g.setColour (theme::panel);
        g.fillRoundedRectangle (24.0f, 64.0f, 672.0f, 100.0f, 12.0f);
        g.fillRoundedRectangle (24.0f, 228.0f, 672.0f, 136.0f, 12.0f);

        g.setFont (juce::Font (juce::FontOptions (16.0f)));
        g.setColour (theme::accent);
        const juce::String status = proc.listening
            ? "Listening... " + juce::String (proc.position.load() / proc.rate, 1) + " / 15 s (play the loudest part)"
            : message;
        g.drawText (status, 36, 76, 648, 32, juce::Justification::centred);

        g.setColour (theme::line);
        g.fillRoundedRectangle (48.0f, 128.0f, 624.0f, 12.0f, 6.0f);
        g.setColour (theme::accent);
        const float db = juce::Decibels::gainToDecibels (meter, -48.0f);
        g.fillRoundedRectangle (48.0f, 128.0f, 624.0f * juce::jlimit (0.0f, 1.0f, (db + 48.0f) / 48.0f), 12.0f, 6.0f);
        g.setColour (theme::dim);
        g.setFont (juce::Font (juce::FontOptions (12.0f)));
        g.drawText ("Output peak " + juce::String (db, 1) + " dB", 48, 142, 624, 16, juce::Justification::centredRight);

        const char* names[] = { "LOW", "MID", "HIGH", "COMP THRESH", "GAIN", "CEILING" };
        for (int i = 0; i < 6; ++i)
            g.drawText (names[i], 24 + i * 112, 236, 112, 16, juce::Justification::centred);
    }

    void resized() override
    {
        style.setBounds (24, 178, 160, 38);
        master.setBounds (200, 178, 320, 38);
        bypass.setBounds (540, 178, 160, 38);
        for (int i = 0; i < 6; ++i)
            knobs[i].setBounds (30 + i * 112, 254, 100, 104);
    }

private:
    void timerCallback() override
    {
        if (proc.analyseNow.exchange (false)) message = proc.analyse();
        meter = juce::jmax (proc.outputPeak.exchange (0.0f), meter * 0.85f);
        master.setButtonText (proc.listening ? "STOP AND MASTER" : "AUTO MASTER");
        repaint();
    }

    MasterProcessor& proc;
    juce::LookAndFeel_V4 look;
    juce::ComboBox style;
    juce::TextButton master { "AUTO MASTER" };
    juce::ToggleButton bypass { "Compare (bypass)" };
    juce::Slider knobs[6];
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> attach[6];
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> styleAttach;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> bypassAttach;
    juce::String message { "Pick a style, click AUTO MASTER, then play your song" };
    float meter = 0.0f;
};

juce::AudioProcessorEditor* MasterProcessor::createEditor() { return new MasterEditor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new MasterProcessor(); }
