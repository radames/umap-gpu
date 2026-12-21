import { DemoModel, type Command } from './demo-model';

const model = new DemoModel();

// The page requests at most one step at a time. Transfer the plot data only,
// leaving the training matrix, graph and optimizer in this worker.
self.onmessage = async ({ data }: MessageEvent<Command>) => {
  try {
    const frame = await model.run(data);
    const transfer: Transferable[] = [];
    if (frame.labels) transfer.push(frame.labels.buffer);
    if (frame.embedding) {
      // The model keeps its own embedding for warm starts.
      frame.embedding = frame.embedding.slice();
      transfer.push(frame.embedding.buffer);
    }
    self.postMessage(frame, { transfer });
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : String(error) });
  }
};
