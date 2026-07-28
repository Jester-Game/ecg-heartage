/*
 * ecg_capture.ino - capture one 10 second single-lead ECG in the exact format the
 * ecg-heartage model was trained on, and emit it as CSV over the serial port.
 *
 * WHY THIS FILE EXISTS
 * The whole project rests on one comparison: a model trained on clinical 12-lead machines
 * (PTB-XL, lead I, 100 Hz) evaluated on recordings from a $5 AD8232 front-end. That
 * comparison is only meaningful if the device hands the model an input drawn from the same
 * representation the model was trained on. Three properties are non-negotiable:
 *
 *   1. exactly 1000 samples covering exactly 10.00 seconds, i.e. 100 Hz
 *   2. per-record z-scoring (subtract mean, divide by standard deviation)
 *   3. no aliased energy inside the 0 to 50 Hz band
 *
 * Property 3 is the one that is easy to get wrong and impossible to fix afterwards, which is
 * why this sketch samples at 500 Hz and decimates by 5 through a real anti-aliasing filter
 * instead of just calling analogRead() 100 times a second. See DECIMATION below.
 *
 * NOT TESTED ON HARDWARE. This is a reference implementation written without a device in
 * hand. It has never been compiled by the Arduino toolchain and never run on an ESP32. Treat
 * every pin number, ESP32 API call and timing claim below as a proposal to be verified, not as
 * a measured result.
 *
 * What HAS been checked: this file compiles clean under g++ -Wall as plain C++ against Arduino
 * stubs, and record() was executed on the host over synthetic ADC codes. Its 1000 output samples
 * match an independent numpy implementation of the same pipeline to 1e-5, so the filter design,
 * the convolution indexing, the decimation and the z-score are known good. The ESP32 timer calls
 * were STUBBED, which means they compile but are in no way validated. See ../README.md.
 *
 * TARGET
 * ESP32 (Arduino core 2.x or 3.x; both timer APIs are handled). ADC1 only, because ADC2 is
 * unusable while WiFi is active. An AVR Uno will not work unmodified: it has 2 KB of SRAM and
 * this sketch needs about 14 KB of buffers.
 *
 * ELECTRODE TOPOLOGY
 * The default build is THREE electrodes (RA, LA and a driven RL reference) with the AD8232 in
 * dc leads-off mode, which is how the SparkFun SEN-12650 ships. That is not a preference: dc
 * leads-off "is used in three-electrode configurations only" (AD8232 Rev. A, p.18), and the
 * two-electrode mode is ac leads-off, in which LOD- "is not used and remains in a logic low
 * state" (p.19). Set LEADS_OFF_MODE below to match how your board is actually strapped, because
 * a sketch that polls LO- on an ac-mode board will wait forever for a signal that cannot arrive.
 * See ../README.md for the two supported topologies and what each one costs you.
 *
 * SAFETY
 * Battery power only. Never connect electrodes to a body while the board is attached to a
 * mains-powered USB port. This is rule 2 in the project README and it is not negotiable.
 */

#include <Arduino.h>
#include <math.h>

/* ------------------------------------------------------------------ pin definitions
 * These are ADC1 / input-capable pins on a classic ESP32 devkit. GPIO 34 is input-only,
 * which is a small safety property: it cannot be driven high by a firmware mistake while an
 * op-amp output is connected to it. Check these against your own board's silkscreen; ESP32
 * variants (S2, S3, C3) renumber their ADC channels.
 */
static const int PIN_ECG  = 34;  // AD8232 OUTPUT -> ADC1_CH6
static const int PIN_LO_P = 32;  // AD8232 LO+  (meaning depends on LEADS_OFF_MODE, see below)
static const int PIN_LO_M = 33;  // AD8232 LO-  (dc mode only; always LOW in ac mode)
static const int PIN_SDN  = 25;  // AD8232 SDN  (active LOW shutdown). Optional; see setup().

/* ------------------------------------------------------------------ leads-off mode
 * Which mode the BOARD is strapped for, not which one you would like. The AD8232's AC/DC pin
 * selects it: tied to GND is dc mode, tied to the positive rail is ac mode (Rev. A, p.18-19).
 * On the SparkFun SEN-12650 that strap is R19 (0 ohm to GND, populated) versus R20 (DNP, to
 * 3.3 V), so an unmodified SparkFun board is dc mode and therefore three-electrode.
 *
 * LEADS_OFF_DC: three electrodes (RA, LA, RL). LO+ high means the +IN/LA electrode is off,
 *               LO- high means the -IN/RA electrode is off, so the firmware can name the
 *               offending electrode. This is the default because it is what the board ships as.
 * LEADS_OFF_AC: two electrodes (RA, LA only). LO+ high means SOME electrode is off and the part
 *               cannot say which; LO- is unused and sits low forever. Polling it here would be
 *               a permanent false negative, which is the dangerous direction: leads-off failing
 *               open lets a railed trace through as if it were a recording.
 *
 * Defined with #ifndef so a test harness or a build flag can select the other mode without
 * editing the sketch.
 */
#define LEADS_OFF_DC 0
#define LEADS_OFF_AC 1
#ifndef LEADS_OFF_MODE
#define LEADS_OFF_MODE LEADS_OFF_DC
#endif

#if LEADS_OFF_MODE == LEADS_OFF_DC
static const char *LEADS_OFF_MODE_NAME = "dc";
static const int   N_ELECTRODES        = 3;
#elif LEADS_OFF_MODE == LEADS_OFF_AC
static const char *LEADS_OFF_MODE_NAME = "ac";
static const int   N_ELECTRODES        = 2;
#else
#error "LEADS_OFF_MODE must be LEADS_OFF_DC or LEADS_OFF_AC"
#endif

/* ------------------------------------------------------------------ acquisition constants */
static const uint32_t FS_RAW = 500;  // hardware timer rate
static const uint32_t FS_OUT = 100;  // what the model expects
static const uint32_t DECIM  = FS_RAW / FS_OUT;  // 5

static const uint16_t N_OUT  = 1000;               // model input length
static const uint32_t N_CONV = N_OUT * DECIM;      // 5000 filtered samples = 10.00 s

/* DECIMATION - why 500 Hz then filter, and not 100 Hz directly.
 *
 * Sampling at 100 Hz puts Nyquist at 50 Hz. Anything above 50 Hz reaching the converter does
 * not disappear, it folds down to |f - 100*k| and lands inside the ECG band, where it is
 * arithmetically indistinguishable from signal. Two concrete cases:
 *
 *   60 Hz mains hum      -> folds to 40 Hz, on top of QRS content
 *   forearm EMG, 20-500  -> 130 Hz folds to 30 Hz, 190 Hz to 10 Hz, 240 Hz to 40 Hz
 *
 * Gripping a pair of metal pads is a sustained isometric contraction, so EMG is not an edge
 * case here, it is the dominant artifact. Once it has folded, no filter can undo it: the
 * interference now occupies the same frequencies as the ECG. Aliasing is irreversible, which
 * is what separates it from ordinary noise.
 *
 * Sampling at 500 Hz first puts Nyquist at 250 Hz, so 50 to 250 Hz is captured unambiguously.
 * The digital low-pass below then removes that band BEFORE decimation, so when we throw away
 * 4 of every 5 samples there is nothing left to fold. Content above 250 Hz still aliases at
 * the 500 Hz stage; that part is the AD8232's own analog low-pass (about 40 Hz in the usual
 * cardiac-monitor configuration), so the chain has an analog anti-alias guarding the 500 Hz
 * sampler and a digital anti-alias guarding the 100 Hz decimator.
 *
 * Filter: 129-tap Hamming-windowed sinc, cutoff 40 Hz, generated at runtime in designLowpass()
 * so the cutoff is a number you can edit rather than an opaque coefficient table. Measured
 * response of this exact design (computed in numpy, see hardware/firmware/README.md):
 * flat within 0.02 dB to 30 Hz, -6 dB at 40 Hz, and no more than -56.7 dB anywhere at or
 * above 50 Hz. That stopband is what makes the decimation safe.
 *
 * 40 Hz is chosen to sit just under the 50 Hz output Nyquist while keeping the QRS: it also
 * happens to match the AD8232's analog band, so the digital stage is not narrowing the signal
 * beyond what the front-end already did.
 */
static const uint16_t N_TAPS   = 129;
static const float FIR_CUT_HZ  = 40.0f;

/* A causal FIR needs N_TAPS-1 samples of run-up before its first fully-valid output. Rather
 * than accept a filter transient inside the 10 s window, or pad with zeros and pretend, we
 * simply record that many extra samples. N_RAW raw samples yield exactly N_CONV valid
 * convolution outputs, so the 1000 emitted samples span a true, transient-free 10.00 s.
 */
static const uint32_t N_RAW = N_CONV + N_TAPS - 1;  // 5128 samples = 10.256 s

/* The AD8232's analog high-pass has a long settling time after the electrodes make contact.
 * Recording during that settle produces a large monotonic ramp which then dominates the
 * per-record standard deviation and shrinks the QRS to near nothing after z-scoring.
 */
static const uint32_t SETTLE_MS = 2000;

/* Reject a record whose raw ADC standard deviation is below this. Z-scoring divides by the
 * standard deviation, so a flat trace does not produce a bad ECG, it produces amplified
 * quantisation noise that looks superficially plausible. Better to refuse.
 */
static const float MIN_RAW_STD_LSB = 2.0f;

static const uint32_t SERIAL_BAUD = 115200;

/* ------------------------------------------------------------------ buffers
 * ~10.3 KB of uint16 + ~0.5 KB of taps + 4 KB of output floats. Comfortable on an ESP32's
 * 520 KB of SRAM, impossible on an AVR Uno.
 */
static uint16_t rawbuf[N_RAW];
static float fir[N_TAPS];
static float out[N_OUT];

/* ------------------------------------------------------------------ timer state
 * WHY A HARDWARE TIMER AND NOT delay()
 *
 * A loop of { read(); delay(2); } does not sample at 500 Hz. Its period is 2 ms PLUS however
 * long the body took, so the true rate is always below nominal and moves around with whatever
 * else the program does. Two things break:
 *
 *   Time base. Suppose the body costs 200 us. The real period is 2.2 ms, so fs is 455 Hz, and
 *   what the firmware calls "10 seconds" is 11 seconds of heartbeats compressed into a
 *   1000-sample window. The model then reads a 60 bpm subject as roughly 66 bpm, and heart
 *   rate is one of the strongest age correlates in the signal. The error is systematic, so it
 *   biases every prediction the same direction instead of averaging out.
 *
 *   Spectral fidelity. Non-uniform sample instants are phase noise. Jitter smears narrowband
 *   content into a raised broadband floor, which defeats the point of the anti-aliasing filter
 *   because the FIR's frequency response is only defined on a uniform grid. Worse, the jitter
 *   here is not random: it correlates with program activity such as serial writes, so it
 *   injects structured artifacts rather than white noise.
 *
 * A hardware timer counts a clock that is independent of code execution, so sample instants
 * are uniform to crystal accuracy and errors do not accumulate. This sketch keeps the ISR
 * trivial (set a flag) and does the analogRead() in the capture loop, because the Arduino-ESP32
 * ADC call is not documented as safe to run from an ISR. The timer still defines WHEN each
 * sample is taken; the residual jitter is the loop's response latency, which is microseconds
 * against a 2000 us period and, crucially, does not accumulate. Any tick the loop fails to
 * service before the next one is counted and aborts the recording rather than being papered
 * over, because a dropped sample silently shortens the time base.
 */
static hw_timer_t *sample_timer = nullptr;
static portMUX_TYPE tick_mux = portMUX_INITIALIZER_UNLOCKED;
static volatile bool tick_pending = false;
static volatile uint32_t missed_ticks = 0;

void IRAM_ATTR onSampleTick() {
  portENTER_CRITICAL_ISR(&tick_mux);
  if (tick_pending) {
    // Previous tick was never consumed, so at least one sample instant was missed and the
    // sampling grid is no longer uniform. Record it; the caller decides what to do.
    missed_ticks++;
  }
  tick_pending = true;
  portEXIT_CRITICAL_ISR(&tick_mux);
}

static void startSampleTimer() {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  // Core 3.x: timerBegin takes the desired tick frequency directly.
  sample_timer = timerBegin(1000000);  // 1 MHz, so one tick is 1 us
  timerAttachInterrupt(sample_timer, &onSampleTick);
  timerAlarm(sample_timer, 1000000UL / FS_RAW, true, 0);
#else
  // Core 2.x: timerBegin takes (timer index, prescaler, count-up). APB is 80 MHz.
  sample_timer = timerBegin(0, 80, true);  // 80 MHz / 80 = 1 MHz
  timerAttachInterrupt(sample_timer, &onSampleTick, true);
  timerAlarmWrite(sample_timer, 1000000UL / FS_RAW, true);
  timerAlarmEnable(sample_timer);
#endif
}

static void stopSampleTimer() {
  if (sample_timer == nullptr) return;
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  timerDetachInterrupt(sample_timer);
  timerEnd(sample_timer);
#else
  timerAlarmDisable(sample_timer);
  timerDetachInterrupt(sample_timer);
  timerEnd(sample_timer);
#endif
  sample_timer = nullptr;
}

/* ------------------------------------------------------------------ leads-off detection
 * Recording through a lead-off event is worse than not recording: the amplifier rails, the
 * trace becomes a large step, and after z-scoring that step is the loudest feature in the
 * record. The model would then be reading an artifact, and because the artifact is a property
 * of the device rather than the person, it would corrupt the cross-device comparison in a way
 * no amount of downstream analysis can detect.
 *
 * WHICH PINS ARE MEANINGFUL DEPENDS ON THE MODE, so this is not the same test in both builds:
 *
 *   dc mode (three electrodes): the part checks each input separately and raises LO+ for the
 *     +IN/LA electrode and LO- for the -IN/RA electrode, so both pins carry information.
 *   ac mode (two electrodes): the part injects a 100 kHz current through the two 10 MOhm bias
 *     resistors and raises LO+ when the loop impedance goes high. It cannot tell which side
 *     opened, and LO- "is not used and remains in a logic low state" (Rev. A, p.19). OR-ing
 *     LO- in would be harmless arithmetically but it would document a check that does not
 *     exist, and the bring-up checklist would then ask for a transition that can never happen.
 *
 * Note that neither mode detects a third failure the RL electrode can produce: in dc mode a
 * detached RL leaves the subject's common-mode potential undefined, which usually rails one
 * input and does show up as leads-off, but "usually" is not "always". Watch the trace.
 */
static inline bool leadsOff() {
#if LEADS_OFF_MODE == LEADS_OFF_DC
  return digitalRead(PIN_LO_P) == HIGH || digitalRead(PIN_LO_M) == HIGH;
#else
  return digitalRead(PIN_LO_P) == HIGH;
#endif
}

/* ------------------------------------------------------------------ filter design
 * Ideal low-pass impulse response 2*fc*sinc(2*fc*k), truncated to N_TAPS and multiplied by a
 * Hamming window to trade a slightly wider transition for a much deeper stopband (a bare
 * rectangular truncation leaks about -21 dB, which is nowhere near enough to make decimation
 * safe). Normalised to unity DC gain so the filter does not change the signal's scale; that
 * is cosmetic here since z-scoring follows, but it keeps the diagnostic ADC statistics
 * readable in the same units as the raw samples.
 */
static void designLowpass(float *h, uint16_t n, float cutoff_hz, float fs) {
  const float fc = cutoff_hz / fs;  // cycles per sample
  const int m = (n - 1) / 2;
  double sum = 0.0;
  for (int i = 0; i < (int)n; i++) {
    const int k = i - m;
    const float sinc = (k == 0) ? (2.0f * fc)
                                : (sinf(2.0f * (float)M_PI * fc * (float)k) / ((float)M_PI * (float)k));
    const float w = 0.54f - 0.46f * cosf(2.0f * (float)M_PI * (float)i / (float)(n - 1));
    h[i] = sinc * w;
    sum += h[i];
  }
  for (int i = 0; i < (int)n; i++) h[i] = (float)(h[i] / sum);
}

/* ------------------------------------------------------------------ capture
 * Returns true only if a full, clean N_RAW-sample block was collected on a uniform grid with
 * both leads attached throughout.
 */
static bool captureRaw() {
  portENTER_CRITICAL(&tick_mux);
  tick_pending = false;
  missed_ticks = 0;
  portEXIT_CRITICAL(&tick_mux);

  startSampleTimer();

  uint32_t i = 0;
  while (i < N_RAW) {
    bool ready = false;
    portENTER_CRITICAL(&tick_mux);
    if (tick_pending) {
      tick_pending = false;
      ready = true;
    }
    portEXIT_CRITICAL(&tick_mux);
    if (!ready) continue;

    rawbuf[i++] = (uint16_t)analogRead(PIN_ECG);

    // Checked every sample, not just at the start. A lead that peels off at second 7 ruins
    // the record just as thoroughly as one that was never attached.
    if (leadsOff()) {
      stopSampleTimer();
      Serial.printf("#ERROR leads_off_during_capture at_sample=%lu\n", (unsigned long)i);
      return false;
    }
  }
  stopSampleTimer();

  if (missed_ticks > 0) {
    // Do not silently emit a record built on a non-uniform grid. Its effective sample rate is
    // unknown, which means its time base is unknown, which means the prediction is unusable.
    Serial.printf("#ERROR missed_ticks=%lu (sampling grid not uniform)\n",
                  (unsigned long)missed_ticks);
    return false;
  }
  return true;
}

/* ------------------------------------------------------------------ decimate + z-score
 * Only the 1000 outputs we actually keep are convolved. Computing all 5000 and then throwing
 * away 4 out of 5 would be 5x the work for identical results; this is the standard reason
 * decimating filters are cheap.
 *
 * out[j] is the valid-convolution output at index j*DECIM, whose window is centred on raw
 * sample j*DECIM + (N_TAPS-1)/2. The mapping is the same affine shift for every j, so the
 * emitted record is a uniformly sampled 10.00 s window, just delayed by the filter's constant
 * 64-sample group delay. Linear phase is why that delay is constant and therefore harmless.
 */
static void decimateAndNormalise() {
  for (uint16_t j = 0; j < N_OUT; j++) {
    const uint32_t base = (uint32_t)j * DECIM;
    float acc = 0.0f;
    for (uint16_t k = 0; k < N_TAPS; k++) {
      acc += fir[k] * (float)rawbuf[base + (N_TAPS - 1) - k];
    }
    out[j] = acc;
  }

  // Per-record z-scoring, matching src/prepare_data.py exactly, including the 1e-8 guard.
  // Accumulate in double: the raw values sit around 2048 LSB, so a float sum of 1000 of them
  // loses precision in the deviations we care about.
  double mean = 0.0;
  for (uint16_t j = 0; j < N_OUT; j++) mean += out[j];
  mean /= (double)N_OUT;

  double var = 0.0;
  for (uint16_t j = 0; j < N_OUT; j++) {
    const double d = out[j] - mean;
    var += d * d;
  }
  const double sd = sqrt(var / (double)N_OUT) + 1e-8;

  for (uint16_t j = 0; j < N_OUT; j++) out[j] = (float)((out[j] - mean) / sd);
}

/* ------------------------------------------------------------------ diagnostics
 * Emitted as comment lines so the host parser ignores them, but a human debugging a bad
 * recording needs them. Saturation and flatline are the two failure modes that produce a
 * record which passes every shape check and is still worthless.
 */
struct RawStats {
  uint16_t vmin;
  uint16_t vmax;
  float mean;
  float sd;
  uint32_t n_clipped;
};

static RawStats rawStats() {
  RawStats s;
  s.vmin = 0xFFFF;
  s.vmax = 0;
  s.n_clipped = 0;
  double sum = 0.0;
  for (uint32_t i = 0; i < N_RAW; i++) {
    const uint16_t v = rawbuf[i];
    if (v < s.vmin) s.vmin = v;
    if (v > s.vmax) s.vmax = v;
    if (v == 0 || v >= 4095) s.n_clipped++;
    sum += v;
  }
  s.mean = (float)(sum / (double)N_RAW);
  double var = 0.0;
  for (uint32_t i = 0; i < N_RAW; i++) {
    const double d = (double)rawbuf[i] - s.mean;
    var += d * d;
  }
  s.sd = (float)sqrt(var / (double)N_RAW);
  return s;
}

/* ------------------------------------------------------------------ emit
 * Framing matters more than it looks. A bare stream of numbers cannot be distinguished from
 * boot chatter, a partial record, or line noise, so the host would happily save a truncated
 * capture. BEGIN/END markers plus a declared count in the END line let record_to_npz.py fail
 * loudly instead.
 */
static void emitCsv(const RawStats &s) {
  Serial.println(F("#ECG-HEARTAGE v1"));
  Serial.printf("#fs_out=%lu n=%u fs_raw=%lu decim=%lu taps=%u cut_hz=%.1f\n",
                (unsigned long)FS_OUT, N_OUT, (unsigned long)FS_RAW,
                (unsigned long)DECIM, N_TAPS, FIR_CUT_HZ);
  // The electrode topology travels with the recording. A gel three-electrode capture and a
  // dry two-pad capture are different experiments, and six months later the npz is the only
  // thing left that remembers which one this was.
  Serial.printf("#leads_off=%s electrodes=%d\n", LEADS_OFF_MODE_NAME, N_ELECTRODES);
  Serial.printf("#adc_mean=%.1f adc_sd=%.2f adc_min=%u adc_max=%u clipped=%lu\n",
                s.mean, s.sd, s.vmin, s.vmax, (unsigned long)s.n_clipped);
  if (s.n_clipped > 0) {
    Serial.println(F("#WARN adc saturated; check electrode contact and AD8232 supply"));
  }
  Serial.println(F("#BEGIN"));
  // 10 values per line. One 12 KB line is a good way to overflow a host-side line buffer.
  for (uint16_t j = 0; j < N_OUT; j++) {
    Serial.print(out[j], 6);
    if (j == N_OUT - 1) Serial.println();
    else if ((j % 10) == 9) Serial.println();
    else Serial.print(',');
  }
  Serial.printf("#END n=%u\n", N_OUT);
}

/* ------------------------------------------------------------------ record */
static void record() {
  if (leadsOff()) {
#if LEADS_OFF_MODE == LEADS_OFF_DC
    // dc mode can name the electrode, so it does: "one of them is loose" is a much worse
    // message to debug at the bench than "the RA one is loose".
    Serial.printf("#ERROR leads_off lo_p=%d lo_m=%d (lo_p high = LA/+IN off, "
                  "lo_m high = RA/-IN off); reseat all three electrodes and retry\n",
                  digitalRead(PIN_LO_P), digitalRead(PIN_LO_M));
#else
    Serial.println(F("#ERROR leads_off lo_p=1 (ac mode reports that an electrode is off, "
                     "not which one); grip both pads and retry"));
#endif
    return;
  }

  Serial.printf("#INFO leads on, settling %lu ms for the analog high-pass\n",
                (unsigned long)SETTLE_MS);
  const uint32_t t0 = millis();
  while (millis() - t0 < SETTLE_MS) {
    if (leadsOff()) {
      Serial.println(F("#ERROR leads_off_during_settle"));
      return;
    }
  }

  Serial.printf("#INFO recording %.3f s at %lu Hz, hold still\n",
                (double)N_RAW / (double)FS_RAW, (unsigned long)FS_RAW);
  if (!captureRaw()) return;

  const RawStats s = rawStats();
  if (s.sd < MIN_RAW_STD_LSB) {
    // Z-scoring would divide this by ~0 and turn quantisation noise into a convincing-looking
    // waveform. Refuse rather than emit something the model will confidently misread.
    Serial.printf("#ERROR flatline adc_sd=%.2f < %.1f LSB; no usable signal\n",
                  s.sd, MIN_RAW_STD_LSB);
    return;
  }

  decimateAndNormalise();
  emitCsv(s);
}

/* ------------------------------------------------------------------ setup / loop */
void setup() {
  Serial.begin(SERIAL_BAUD);
  while (!Serial && millis() < 3000) { /* USB CDC boards need a moment; do not block forever */ }

  pinMode(PIN_LO_P, INPUT);
  pinMode(PIN_LO_M, INPUT);

  // SDN is active LOW. Driving it HIGH holds the AD8232 out of shutdown. If your breakout
  // does not expose SDN, delete these two lines; the part defaults to running.
  pinMode(PIN_SDN, OUTPUT);
  digitalWrite(PIN_SDN, HIGH);

  analogReadResolution(12);  // 0..4095, the ESP32 SAR ADC's native depth
  // 11 dB attenuation is the setting that spans roughly the full 0 to 3.3 V rail, which is
  // what the AD8232 output swings across. The ESP32 SAR ADC is noticeably non-linear near
  // both rails; that is a real, unmodelled difference from PTB-XL's clinical converters and
  // belongs in the write-up rather than being hidden here.
  analogSetPinAttenuation(PIN_ECG, ADC_11db);

  designLowpass(fir, N_TAPS, FIR_CUT_HZ, (float)FS_RAW);

  Serial.println();
  Serial.println(F("#ECG-HEARTAGE capture firmware"));
  Serial.printf("#config fs_raw=%lu fs_out=%lu n_out=%u n_raw=%lu taps=%u cut_hz=%.1f\n",
                (unsigned long)FS_RAW, (unsigned long)FS_OUT, N_OUT,
                (unsigned long)N_RAW, N_TAPS, FIR_CUT_HZ);
  // Printed at boot as well as in every record, because the first bring-up question is
  // "is this firmware expecting the same board I actually strapped?".
  Serial.printf("#config leads_off=%s electrodes=%d\n", LEADS_OFF_MODE_NAME, N_ELECTRODES);
  Serial.println(F("#send 'r' to record 10 s, 's' for lead status"));
}

void loop() {
  if (!Serial.available()) return;
  const int c = Serial.read();
  if (c == 'r' || c == 'R') {
    record();
  } else if (c == 's' || c == 'S') {
    // lo_m is still printed in ac mode, annotated, rather than hidden: seeing a hard 0 next to
    // the word "unused" is what stops someone spending an afternoon wondering why it never
    // toggles. leads_off= is repeated here so a status line alone identifies the build.
#if LEADS_OFF_MODE == LEADS_OFF_DC
    Serial.printf("#STATUS leads_off=dc lo_p=%d lo_m=%d adc=%d\n",
                  digitalRead(PIN_LO_P), digitalRead(PIN_LO_M), analogRead(PIN_ECG));
#else
    Serial.printf("#STATUS leads_off=ac lo_p=%d lo_m=%d (lo_m is unused in ac mode) adc=%d\n",
                  digitalRead(PIN_LO_P), digitalRead(PIN_LO_M), analogRead(PIN_ECG));
#endif
  }
  // Anything else (newlines from the serial monitor, stray bytes) is ignored on purpose.
}
