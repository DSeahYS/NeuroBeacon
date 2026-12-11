export const EEG_BUFFER_CAPACITY = 1600;
export const DEFAULT_SFREQ = 200;

export class EegTraceBuffer {
  readonly capacity: number;
  readonly ch1: Float32Array;
  readonly ch2: Float32Array;
  sfreq: number;
  channels: [string, string];
  filled = 0;
  version = 0;

  constructor(capacity: number = EEG_BUFFER_CAPACITY) {
    this.capacity = capacity;
    this.ch1 = new Float32Array(capacity);
    this.ch2 = new Float32Array(capacity);
    this.sfreq = DEFAULT_SFREQ;
    this.channels = ["Fp1", "Fp2"];
  }

  pushChunk(
    s0: readonly number[],
    s1: readonly number[],
    sfreq: number,
    channels: [string, string],
  ): void {
    const n = Math.min(s0.length, s1.length);
    this.sfreq = sfreq > 0 ? sfreq : DEFAULT_SFREQ;
    this.channels = channels;
    if (n === 0) return;

    if (n >= this.capacity) {
      const offset = n - this.capacity;
      for (let i = 0; i < this.capacity; i++) {
        this.ch1[i] = s0[offset + i] ?? 0;
        this.ch2[i] = s1[offset + i] ?? 0;
      }
      this.filled = this.capacity;
      this.version += 1;
      return;
    }

    this.ch1.copyWithin(0, n);
    this.ch2.copyWithin(0, n);
    const start = this.capacity - n;
    for (let i = 0; i < n; i++) {
      this.ch1[start + i] = s0[i] ?? 0;
      this.ch2[start + i] = s1[i] ?? 0;
    }
    this.filled = Math.min(this.capacity, this.filled + n);
    this.version += 1;
  }

  reset(channels?: [string, string]): void {
    this.ch1.fill(0);
    this.ch2.fill(0);
    this.filled = 0;
    if (channels) {
      this.channels = channels;
    }
    this.version += 1;
  }
}
