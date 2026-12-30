'use strict';

// One stream per press. Web Audio supplies device-rate floats, even when the
// microphone constraint requested a different sample rate. Never play the mic.
const rate = 16000, limit = rate * 60, packet = rate / 10;
const radius = 32, phases = 128;
const cutoff = Math.min(1, 14600 / sampleRate);
const kernels = Array.from({length:phases}, (_, phase) => {
    // Hann-windowed low-pass sinc. Normalize each fractional phase to unit gain.
    const weights = new Float32Array(2 * radius);
    let sum = 0;
    for (let i = 0; i < weights.length; i++) {
        const x = i + 1 - radius - phase / phases;
        const sinc = x === 0 ? cutoff : Math.sin(Math.PI * cutoff * x) / (Math.PI * x);
        sum += weights[i] = sinc * (.5 + .5 * Math.cos(Math.PI * x / radius));
    }
    return weights.map(w => w / sum);
});

class CupstringPCM extends AudioWorkletProcessor {
    constructor() {
        super();
        this.ring = new Float32Array(128);
        this.chunk = new Int16Array(packet);
        this.input = this.samples = this.used = 0;
        this.finished = false;
        this.port.onmessage = e => {
            if (e.data === 'finish') this.finish();
            if (e.data === 'cancel') this.stop();
        };
    }

    send() {
        if (!this.used) return;
        const pcm = this.chunk.slice(0, this.used);
        this.port.postMessage({pcm}, [pcm.buffer]);
        this.used = 0;
    }

    drain(final) {
        // Use an absolute integer output position, including across render blocks.
        const available = Math.min(limit, Math.floor(this.input * rate / sampleRate));
        while (this.samples < available) {
            const position = this.samples * sampleRate / rate;
            const center = Math.floor(position);
            if (!final && center + radius >= this.input) break;
            const coeff = kernels[Math.floor((position - center) * phases)];
            let value = 0;
            for (let k = 0; k < coeff.length; k++) {
                const i = center + 1 - radius + k;
                if (i >= 0 && i < this.input) value += this.ring[i & 127] * coeff[k];
            }
            this.chunk[this.used++] = Math.max(-32768, Math.min(32767, Math.round(value * 32768)));
            this.samples++;
            if (this.used === packet) this.send();
        }
    }

    finish() {
        if (this.finished) return;
        this.drain(true);
        this.send();
        this.port.postMessage({ended:this.samples});
        this.stop();
    }

    stop() {
        // A cancelled worklet must neither flush its tail nor stay active when
        // the shared context resumes for the next press.
        this.finished = true;
        this.used = 0;
        this.chunk.fill(0);
        this.ring.fill(0);
    }

    process(inputs) {
        if (this.finished) return false;
        const audio = inputs[0]?.[0];
        if (!audio?.length) return true;
        if (!this.input) this.port.postMessage({started:true});
        for (let i = 0; i < audio.length; i++) {
            this.ring[this.input++ & 127] = audio[i];
            if (!(this.input & 31)) this.drain(false);
            if (this.input >= sampleRate * 60) {
                this.finish();
                return false;
            }
        }
        return true;
    }
}

registerProcessor('cupstring-pcm-v1', CupstringPCM);
