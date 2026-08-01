// Minimal .safetensors reader — enough for this app's checkpoints and no more.
//
// Layout: 8-byte little-endian header length, then that many bytes of UTF-8
// JSON describing each tensor, then the raw tensor bytes. Every `data_offsets`
// pair is relative to the start of that data region.

const DTYPE_READERS = {
  F32: { bytes: 4, array: Float32Array },
  F64: { bytes: 8, array: Float64Array },
};

/** Parse an ArrayBuffer into { name: { dtype, shape, data } }. */
export function parseSafetensors(buffer) {
  const view = new DataView(buffer);
  if (buffer.byteLength < 8) {
    throw new Error("not a safetensors file: shorter than its 8-byte header length");
  }

  const headerLength = Number(view.getBigUint64(0, true));
  if (headerLength <= 0 || 8 + headerLength > buffer.byteLength) {
    throw new Error(`safetensors header length ${headerLength} does not fit the file`);
  }

  const headerText = new TextDecoder().decode(
    new Uint8Array(buffer, 8, headerLength),
  );
  let header;
  try {
    header = JSON.parse(headerText);
  } catch (err) {
    throw new Error(`safetensors header is not valid JSON: ${err.message}`);
  }

  const dataStart = 8 + headerLength;
  const tensors = {};

  for (const [name, entry] of Object.entries(header)) {
    if (name === "__metadata__") continue;

    const reader = DTYPE_READERS[entry.dtype];
    if (!reader) {
      throw new Error(`tensor "${name}" has unsupported dtype ${entry.dtype}`);
    }

    const [begin, end] = entry.data_offsets;
    if (dataStart + end > buffer.byteLength) {
      throw new Error(`tensor "${name}" runs past the end of the file`);
    }

    const elements = entry.shape.reduce((a, b) => a * b, 1);
    if ((end - begin) !== elements * reader.bytes) {
      throw new Error(
        `tensor "${name}" byte span ${end - begin} does not match shape ` +
          `[${entry.shape}] of ${entry.dtype}`,
      );
    }

    // The data region is not guaranteed to be aligned for a typed-array view
    // onto the original buffer, so copy the slice out.
    tensors[name] = {
      dtype: entry.dtype,
      shape: entry.shape,
      data: new reader.array(buffer.slice(dataStart + begin, dataStart + end)),
    };
  }

  return tensors;
}

/** Fetch and parse a checkpoint, with errors that name the URL. */
export async function loadSafetensors(url) {
  let response;
  try {
    response = await fetch(url);
  } catch (err) {
    throw new Error(
      `could not fetch ${url} (${err.message}). This page must be served over ` +
        `http — opening index.html via file:// will not work.`,
    );
  }
  if (!response.ok) {
    throw new Error(`could not fetch ${url}: HTTP ${response.status}`);
  }
  return parseSafetensors(await response.arrayBuffer());
}
