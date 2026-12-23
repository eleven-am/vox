class ReplyMeter extends AudioWorkletProcessor {
    constructor() {
        super();
        this.response = null;
        this.reported = false;
        this.port.onmessage = ({ data }) => {
            this.response = data.id;
            this.reported = false;
        };
    }

    process(inputs, outputs) {
        const signal = inputs[0][0];
        const out = outputs[0][0];
        if (signal && out) out.set(signal);
        if (this.response && signal) {
            let last = -1;
            for (let i = 0; i < signal.length; i++) {
                if (Math.abs(signal[i]) > 0.008) {
                    if (!this.reported) {
                        this.reported = true;
                        this.port.postMessage({
                            kind: "first", id: this.response, time: (currentFrame + i) / sampleRate,
                        });
                    }
                    last = i;
                }
            }
            if (last !== -1) this.port.postMessage({
                kind: "last", id: this.response, time: (currentFrame + last) / sampleRate,
            });
        }
        return true;
    }
}

registerProcessor("first-reply-sample", ReplyMeter);
