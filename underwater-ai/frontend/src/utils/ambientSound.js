// Optional Web Audio API underwater hydrophone ambience (off by default)

class UnderwaterAmbience {
  constructor() {
    this.ctx = null;
    this.gainNode = null;
    this.noiseSource = null;
    this.lfo = null;
    this.playing = false;
  }

  start() {
    if (this.playing) return;
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      this.ctx = new AudioCtx();

      // Create soft brown-ish ocean noise buffer
      const bufferSize = this.ctx.sampleRate * 3;
      const buffer = this.ctx.createBuffer(1, bufferSize, this.ctx.sampleRate);
      const data = buffer.getChannelData(0);
      let lastOut = 0.0;
      for (let i = 0; i < bufferSize; i++) {
        const white = Math.random() * 2 - 1;
        data[i] = (lastOut + 0.02 * white) / 1.02;
        lastOut = data[i];
        data[i] *= 2.5;
      }

      const noise = this.ctx.createBufferSource();
      noise.buffer = buffer;
      noise.loop = true;

      // Low-pass filter for muffled underwater depth
      const filter = this.ctx.createBiquadFilter();
      filter.type = "lowpass";
      filter.frequency.value = 260;

      // Slow swell LFO modulating filter frequency
      this.lfo = this.ctx.createOscillator();
      this.lfo.frequency.value = 0.14;
      const lfoGain = this.ctx.createGain();
      lfoGain.gain.value = 90;
      this.lfo.connect(lfoGain);
      lfoGain.connect(filter.frequency);

      this.gainNode = this.ctx.createGain();
      this.gainNode.gain.setValueAtTime(0.0001, this.ctx.currentTime);
      this.gainNode.gain.exponentialRampToValueAtTime(0.09, this.ctx.currentTime + 1.2);

      noise.connect(filter);
      filter.connect(this.gainNode);
      this.gainNode.connect(this.ctx.destination);

      noise.start();
      this.lfo.start();
      this.noiseSource = noise;
      this.playing = true;
    } catch {
      this.playing = false;
    }
  }

  stop() {
    if (!this.playing || !this.ctx) return;
    try {
      this.gainNode.gain.exponentialRampToValueAtTime(0.0001, this.ctx.currentTime + 0.5);
      setTimeout(() => {
        try {
          this.noiseSource?.stop();
          this.lfo?.stop();
          this.ctx?.close();
        } catch {}
        this.ctx = null;
        this.playing = false;
      }, 550);
    } catch {
      this.playing = false;
    }
  }

  toggle() {
    if (this.playing) {
      this.stop();
      return false;
    }
    this.start();
    return true;
  }
}

export const ambience = new UnderwaterAmbience();
