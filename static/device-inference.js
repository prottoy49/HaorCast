const PIXELS = 256 * 256;
const RUNTIME_VERSION = "1.22.0";
const MODEL_THRESHOLDS = {
  rgb_unetpp: { kind: "rgb" },
  s6_unetpp: { kind: "sentinel" },
  pnet_pp: { kind: "pnet" },
  s6_unet: { kind: "sentinel" },
  s6_deeplab: { kind: "sentinel" },
  s6_fpn: { kind: "sentinel" },
  s6_manet: { kind: "sentinel" },
};

function decodeBytes(encoded) {
  const binary = atob(encoded);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return bytes;
}

function decodeFloat32(encoded) {
  const bytes = decodeBytes(encoded);
  if (bytes.byteLength % Float32Array.BYTES_PER_ELEMENT !== 0) {
    throw new Error("Received an invalid model input tensor.");
  }
  return new Float32Array(bytes.buffer);
}

function tensorShape(data) {
  const channels = data.length / PIXELS;
  if (!Number.isInteger(channels)) throw new Error("Received an invalid model input shape.");
  return [1, channels, 256, 256];
}

function softmax(logits) {
  if (logits.length !== PIXELS * 3) throw new Error("A model returned an unexpected output shape.");
  const probabilities = new Float32Array(logits.length);
  for (let pixel = 0; pixel < PIXELS; pixel += 1) {
    const max = Math.max(logits[pixel], logits[PIXELS + pixel], logits[2 * PIXELS + pixel]);
    const a = Math.exp(logits[pixel] - max);
    const b = Math.exp(logits[PIXELS + pixel] - max);
    const c = Math.exp(logits[2 * PIXELS + pixel] - max);
    const total = a + b + c;
    probabilities[pixel] = a / total;
    probabilities[PIXELS + pixel] = b / total;
    probabilities[2 * PIXELS + pixel] = c / total;
  }
  return probabilities;
}

function flipTensor(input, horizontal) {
  const output = new Float32Array(input.length);
  const channels = input.length / PIXELS;
  for (let channel = 0; channel < channels; channel += 1) {
    const offset = channel * PIXELS;
    for (let y = 0; y < 256; y += 1) {
      for (let x = 0; x < 256; x += 1) {
        const source = offset + y * 256 + x;
        const target = offset + (horizontal ? y * 256 + (255 - x) : (255 - y) * 256 + x);
        output[target] = input[source];
      }
    }
  }
  return output;
}

function flipProbabilities(probabilities, horizontal) {
  const output = new Float32Array(probabilities.length);
  for (let channel = 0; channel < 3; channel += 1) {
    const offset = channel * PIXELS;
    for (let y = 0; y < 256; y += 1) {
      for (let x = 0; x < 256; x += 1) {
        const target = offset + y * 256 + x;
        const source = offset + (horizontal ? y * 256 + (255 - x) : (255 - y) * 256 + x);
        output[target] = probabilities[source];
      }
    }
  }
  return output;
}

function labelComponents(binary, width = 256, height = 256) {
  const labels = new Int32Array(binary.length);
  const queue = new Int32Array(binary.length);
  const components = [];
  let nextLabel = 0;

  for (let seed = 0; seed < binary.length; seed += 1) {
    if (!binary[seed] || labels[seed]) continue;
    nextLabel += 1;
    let head = 0;
    let tail = 0;
    queue[tail++] = seed;
    labels[seed] = nextLabel;
    const pixels = [];

    while (head < tail) {
      const current = queue[head++];
      pixels.push(current);
      const x = current % width;
      const y = Math.floor(current / width);
      for (let dy = -1; dy <= 1; dy += 1) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx += 1) {
          if (dx === 0 && dy === 0) continue;
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          const neighbor = ny * width + nx;
          if (binary[neighbor] && !labels[neighbor]) {
            labels[neighbor] = nextLabel;
            queue[tail++] = neighbor;
          }
        }
      }
    }
    components.push(pixels);
  }
  return components;
}

function removeSmallComponents(mask, minimumRiverArea, minimumFloodArea) {
  const cleaned = new Uint8Array(mask.length);
  for (const [classId, threshold] of [[1, minimumRiverArea], [2, minimumFloodArea]]) {
    const binary = new Uint8Array(mask.length);
    for (let pixel = 0; pixel < mask.length; pixel += 1) binary[pixel] = mask[pixel] === classId ? 1 : 0;
    for (const component of labelComponents(binary)) {
      if (component.length >= threshold) {
        for (const pixel of component) cleaned[pixel] = classId;
      }
    }
  }
  return cleaned;
}

function cleanSentinelMask(probabilities, prior, veto, riverThreshold, waterThreshold, minRiverArea) {
  const rawClass = new Uint8Array(PIXELS);
  const waterMask = new Uint8Array(PIXELS);
  const riverMask = new Uint8Array(PIXELS);
  const unionMask = new Uint8Array(PIXELS);
  const waterProb = new Float32Array(PIXELS);
  const riverConditional = new Float32Array(PIXELS);

  for (let pixel = 0; pixel < PIXELS; pixel += 1) {
    const river = probabilities[PIXELS + pixel];
    const flood = probabilities[2 * PIXELS + pixel];
    const water = river + flood;
    waterProb[pixel] = water;
    rawClass[pixel] = river > probabilities[pixel] && river >= flood ? 1
      : flood > probabilities[pixel] && flood > river ? 2 : 0;
    waterMask[pixel] = rawClass[pixel] > 0 && water >= waterThreshold && !veto[pixel] ? 1 : 0;
    const conditional = river / Math.max(water, 1e-6);
    riverConditional[pixel] = conditional;
    const refined = 0.35 * conditional + 0.65 * prior[pixel];
    riverMask[pixel] = waterMask[pixel] && refined >= riverThreshold ? 1 : 0;
    const tributary = waterMask[pixel] && conditional >= 0.22 && prior[pixel] >= 0.16;
    unionMask[pixel] = riverMask[pixel] || tributary ? 1 : 0;
  }

  const dilated = new Uint8Array(PIXELS);
  for (let y = 0; y < 256; y += 1) {
    for (let x = 0; x < 256; x += 1) {
      const pixel = y * 256 + x;
      for (let dy = -1; dy <= 1 && !dilated[pixel]; dy += 1) {
        const ny = y + dy;
        if (ny < 0 || ny >= 256) continue;
        for (let dx = -1; dx <= 1; dx += 1) {
          const nx = x + dx;
          if (nx >= 0 && nx < 256 && unionMask[ny * 256 + nx]) {
            dilated[pixel] = 1;
            break;
          }
        }
      }
    }
  }

  const closed = new Uint8Array(PIXELS);
  for (let y = 0; y < 256; y += 1) {
    for (let x = 0; x < 256; x += 1) {
      const pixel = y * 256 + x;
      let all = true;
      for (let dy = -1; dy <= 1 && all; dy += 1) {
        const ny = y + dy;
        if (ny < 0 || ny >= 256) continue;
        for (let dx = -1; dx <= 1; dx += 1) {
          const nx = x + dx;
          if (nx < 0 || nx >= 256) continue;
          if (!dilated[ny * 256 + nx]) {
            all = false;
            break;
          }
        }
      }
      closed[pixel] = all ? 1 : 0;
    }
  }

  const recoveredRiver = new Uint8Array(PIXELS);
  for (const component of labelComponents(closed)) {
    let count = 0;
    let hasCore = false;
    let conditionalTotal = 0;
    let priorTotal = 0;
    for (const pixel of component) {
      if (!unionMask[pixel]) continue;
      count += 1;
      hasCore ||= Boolean(riverMask[pixel]);
      conditionalTotal += riverConditional[pixel];
      priorTotal += prior[pixel];
    }
    const standalone = count >= 60
      && conditionalTotal / count >= 0.55
      && priorTotal / count >= 0.30;
    if (hasCore || standalone) {
      for (const pixel of component) {
        if (unionMask[pixel]) recoveredRiver[pixel] = 1;
      }
    }
  }

  const prediction = new Uint8Array(PIXELS);
  let fallbackTotal = 0;
  for (let pixel = 0; pixel < PIXELS; pixel += 1) {
    if (waterMask[pixel]) {
      prediction[pixel] = recoveredRiver[pixel] ? 1 : 2;
    }
    fallbackTotal += Math.max(
      probabilities[pixel],
      probabilities[PIXELS + pixel],
      probabilities[2 * PIXELS + pixel],
    );
  }
  const minimumRiverArea = minRiverArea || 9;
  const cleaned = removeSmallComponents(prediction, minimumRiverArea, 9);
  let confidenceTotal = 0;
  let confidenceCount = 0;
  for (let pixel = 0; pixel < PIXELS; pixel += 1) {
    if (cleaned[pixel]) {
      confidenceTotal += waterProb[pixel];
      confidenceCount += 1;
    }
  }
  if (!confidenceCount) confidenceTotal = fallbackTotal / PIXELS;
  else confidenceTotal /= confidenceCount;
  return { mask: cleaned, confidence: confidenceTotal * 100 };
}

function inferMask(probabilities, modelKey, prior, veto) {
  if (modelKey === "rgb_unetpp") {
    const mask = new Uint8Array(PIXELS);
    let confidenceTotal = 0;
    let confidenceCount = 0;
    let fallbackTotal = 0;
    for (let pixel = 0; pixel < PIXELS; pixel += 1) {
      const river = probabilities[PIXELS + pixel];
      const flood = probabilities[2 * PIXELS + pixel];
      const water = river + flood;
      const isWater = water >= 0.40 || river >= 0.35 || flood >= 0.30;
      if (isWater) mask[pixel] = river >= flood ? 1 : 2;
      fallbackTotal += Math.max(probabilities[pixel], river, flood);
    }
    const cleaned = removeSmallComponents(mask, 15, 15);
    for (let pixel = 0; pixel < PIXELS; pixel += 1) {
      if (cleaned[pixel]) {
        confidenceTotal += Math.max(
          probabilities[pixel],
          probabilities[PIXELS + pixel],
          probabilities[2 * PIXELS + pixel],
        );
        confidenceCount += 1;
      }
    }
    const confidence = confidenceCount
      ? confidenceTotal / confidenceCount
      : fallbackTotal / PIXELS;
    return { mask: cleaned, confidence: confidence * 100 };
  }

  const isPnet = modelKey === "pnet_pp";
  return cleanSentinelMask(
    probabilities,
    prior,
    veto,
    isPnet ? 0.63 : 0.70,
    isPnet ? 0.62 : 0.55,
    isPnet ? 25 : 9,
  );
}

function computeStats(mask, lat, zoom) {
  const latRadians = lat * Math.PI / 180;
  const worldSize = 256 * (2 ** zoom);
  const centerY = (1 - Math.asinh(Math.tan(latRadians)) / Math.PI) / 2 * worldSize;
  const y0 = Math.round(centerY) - 128;
  let riverKm2 = 0;
  let floodKm2 = 0;
  let riverPixels = 0;
  let floodPixels = 0;
  for (let row = 0; row < 256; row += 1) {
    const y = y0 + row + 0.5;
    const rowLat = Math.atan(Math.sinh(Math.PI * (1 - 2 * y / worldSize)));
    const metersPerPixel = 156543.03392 * Math.cos(rowLat) / (2 ** zoom);
    const pixelArea = metersPerPixel ** 2 / 1e6;
    for (let col = 0; col < 256; col += 1) {
      const category = mask[row * 256 + col];
      if (category === 1) {
        riverKm2 += pixelArea;
        riverPixels += 1;
      } else if (category === 2) {
        floodKm2 += pixelArea;
        floodPixels += 1;
      }
    }
  }
  return {
    river_km2: riverKm2,
    flood_km2: floodKm2,
    flood_pct: floodPixels / PIXELS * 100,
    river_pct: riverPixels / PIXELS * 100,
  };
}

function waterIoU(mask, pnetMask) {
  let intersection = 0;
  let union = 0;
  for (let pixel = 0; pixel < PIXELS; pixel += 1) {
    const first = mask[pixel] > 0;
    const second = pnetMask[pixel] > 0;
    if (first || second) union += 1;
    if (first && second) intersection += 1;
  }
  return union ? intersection / union * 100 : 100;
}

function canvasFromPixels(pixels) {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  canvas.getContext("2d").putImageData(new ImageData(pixels, 256, 256), 0, 0);
  return canvas;
}

async function imagePixels(dataUrl) {
  const image = new Image();
  image.src = dataUrl;
  await image.decode();
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(image, 0, 0, 256, 256);
  return context.getImageData(0, 0, 256, 256).data;
}

function maskPixels(mask) {
  const pixels = new Uint8ClampedArray(PIXELS * 4);
  for (let index = 0; index < PIXELS; index += 1) {
    const offset = index * 4;
    if (mask[index] === 1) pixels.set([13, 89, 242, 255], offset);
    else if (mask[index] === 2) pixels.set([250, 217, 26, 255], offset);
    else pixels.set([20, 23, 28, 255], offset);
  }
  return pixels;
}

function overlayPixels(base, mask) {
  const pixels = new Uint8ClampedArray(PIXELS * 4);
  for (let index = 0; index < PIXELS; index += 1) {
    const offset = index * 4;
    const color = mask[index] === 1 ? [13, 89, 242] : mask[index] === 2 ? [250, 217, 26] : null;
    if (color) {
      for (let channel = 0; channel < 3; channel += 1) {
        pixels[offset + channel] = Math.round(base[offset + channel] * 0.25 + color[channel] * 0.75);
      }
    } else {
      pixels[offset] = base[offset];
      pixels[offset + 1] = base[offset + 1];
      pixels[offset + 2] = base[offset + 2];
    }
    pixels[offset + 3] = 255;
  }
  return pixels;
}

function makeGrid(images, imageSamples, masks, results, staticPixels, s2Pixels, window, lat, lon, zoom, provider) {
  const canvas = document.createElement("canvas");
  const panelWidth = 256;
  const titleHeight = 48;
  const footerHeight = 42;
  canvas.width = panelWidth * 7;
  canvas.height = (panelWidth + titleHeight) * 2 + footerHeight;
  const context = canvas.getContext("2d");
  context.fillStyle = "#16181d";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.font = "bold 12px Arial";
  context.textBaseline = "top";

  const firstRow = [
    ["Static RGB input", imageSamples.static],
    ["Sentinel-2 true RGB", imageSamples.s2],
    ["False-color NIR", imageSamples.false_nir],
    ["Sentinel-1 VV", imageSamples.sar_vv],
    ["Sentinel-1 VH", imageSamples.sar_vh],
    ["3-Ch RGB raw mask", null],
    ["PNet++ raw mask", null],
  ];
  firstRow.forEach(([title, image], index) => {
    const x = index * panelWidth;
    context.fillStyle = "#16181d";
    context.fillRect(x, 0, panelWidth, titleHeight);
    context.fillStyle = index === 6 ? "#ffd54f" : "#ffffff";
    context.fillText(title, x + 7, 7, panelWidth - 14);
    if (image) {
      context.drawImage(canvasFromPixels(image), x, titleHeight, panelWidth, panelWidth);
    } else {
      const modelKey = index === 5 ? "rgb_unetpp" : "pnet_pp";
      const modelIndex = results.findIndex((result) => result.key === modelKey);
      const imageCanvas = canvasFromPixels(maskPixels(masks[modelIndex]));
      context.drawImage(imageCanvas, x, titleHeight, panelWidth, panelWidth);
    }
  });

  results.forEach((result, index) => {
    const x = index * panelWidth;
    const y = panelWidth + titleHeight;
    context.fillStyle = "#16181d";
    context.fillRect(x, y, panelWidth, titleHeight);
    context.fillStyle = result.key === "pnet_pp" ? "#ffd54f" : "#ffffff";
    const title = `${index + 8}. ${result.label}`;
    context.fillText(title, x + 7, y + 5, panelWidth - 14);
    context.font = "11px Arial";
    context.fillText(`River ${result.stats.river_pct.toFixed(1)}% (${result.stats.river_km2.toFixed(2)} km²)`, x + 7, y + 21, panelWidth - 14);
    context.fillText(`Flood ${result.stats.flood_pct.toFixed(1)}% (${result.stats.flood_km2.toFixed(2)} km²)`, x + 7, y + 34, panelWidth - 14);
    context.font = "bold 12px Arial";
    const base = result.key === "rgb_unetpp" ? staticPixels : s2Pixels;
    const imageCanvas = canvasFromPixels(overlayPixels(base, masks[index]));
    context.drawImage(imageCanvas, x, y + titleHeight, panelWidth, panelWidth);
  });

  const footerY = canvas.height - footerHeight;
  context.fillStyle = "#16181d";
  context.fillRect(0, footerY, canvas.width, footerHeight);
  context.fillStyle = "#e0e6f0";
  context.font = "bold 12px Arial";
  context.fillText(
    `7-model browser inference · ${provider.toUpperCase()} · ${lat.toFixed(4)}, ${lon.toFixed(4)} · Zoom ${zoom} · ${window[0]} to ${window[1]}`,
    8,
    footerY + 13,
    canvas.width - 16,
  );
  return canvas.toDataURL("image/jpeg", 0.9);
}

export async function runBrowserAnalysis(prepared, provider, setStatus) {
  if (provider === "webgpu" && !navigator.gpu) {
    throw new Error("WebGPU is not available in this browser. Choose CPU or try a current Chrome/Edge browser.");
  }
  if (provider === "webgpu" && !(await navigator.gpu.requestAdapter())) {
    throw new Error("No compatible WebGPU adapter was found. Choose CPU instead.");
  }

  setStatus("Loading the browser inference runtime…");
  const runtimeUrl = provider === "webgpu"
    ? `https://cdn.jsdelivr.net/npm/onnxruntime-web@${RUNTIME_VERSION}/dist/ort.webgpu.bundle.min.mjs`
    : `https://cdn.jsdelivr.net/npm/onnxruntime-web@${RUNTIME_VERSION}/dist/ort.wasm.bundle.min.mjs`;
  const ort = await import(runtimeUrl);
  ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${RUNTIME_VERSION}/dist/`;
  ort.env.wasm.numThreads = 1;

  const rgbInput = decodeFloat32(prepared.inputs.rgb);
  const sentinelInput = decodeFloat32(prepared.inputs.sentinel);
  const pnetInput = decodeFloat32(prepared.inputs.pnet);
  const prior = decodeFloat32(prepared.inputs.prior);
  const veto = decodeBytes(prepared.inputs.veto);
  const masks = [];
  const results = [];

  for (const model of prepared.models) {
    const inputData = model.key === "rgb_unetpp"
      ? rgbInput
      : model.key === "pnet_pp" ? pnetInput : sentinelInput;
    const inputShape = tensorShape(inputData);
    setStatus(`Loading ${model.label} on your ${provider === "webgpu" ? "GPU" : "CPU"}…`);
    const session = await ort.InferenceSession.create(`/static/models/${model.file}`, {
      executionProviders: [provider],
      graphOptimizationLevel: "all",
    });
    try {
      const runOnce = async (data) => {
        const tensor = new ort.Tensor("float32", data, inputShape);
        const output = await session.run({ [session.inputNames[0]]: tensor });
        return output[session.outputNames[0]].data;
      };

      await runOnce(inputData);
      const start = performance.now();
      const original = softmax(await runOnce(inputData));
      const latency = performance.now() - start;
      const horizontal = softmax(await runOnce(flipTensor(inputData, true)));
      const vertical = softmax(await runOnce(flipTensor(inputData, false)));
      const alignedHorizontal = flipProbabilities(horizontal, true);
      const alignedVertical = flipProbabilities(vertical, false);
      const averaged = new Float32Array(original.length);
      for (let index = 0; index < averaged.length; index += 1) {
        averaged[index] = (original[index] + alignedHorizontal[index] + alignedVertical[index]) / 3;
      }
      const prediction = inferMask(averaged, model.key, prior, veto);
      const stats = computeStats(prediction.mask, prepared.lat, prepared.zoom);
      masks.push(prediction.mask);
      results.push({
        ...model,
        river_km2: Number(stats.river_km2.toFixed(3)),
        flood_km2: Number(stats.flood_km2.toFixed(3)),
        flood_pct: Number(stats.flood_pct.toFixed(1)),
        conf: Number(prediction.confidence.toFixed(1)),
        ms: Number(latency.toFixed(1)),
        stats,
      });
    } finally {
      await session.release();
    }
  }

  const pnetIndex = results.findIndex((result) => result.key === "pnet_pp");
  const pnetMask = masks[pnetIndex];
  results.forEach((result, index) => {
    result.iou = Number(waterIoU(masks[index], pnetMask).toFixed(1));
  });

  setStatus("Rendering the comparison results…");
  const imageSamples = {};
  await Promise.all(Object.entries(prepared.images).map(async ([key, image]) => {
    imageSamples[key] = await imagePixels(image);
  }));
  const staticPixels = imageSamples.static;
  const s2Pixels = imageSamples.s2;
  const overlay = canvasFromPixels(overlayPixels(s2Pixels, pnetMask)).toDataURL("image/png");
  const grid = makeGrid(
    prepared.images,
    imageSamples,
    masks,
    results,
    staticPixels,
    s2Pixels,
    prepared.window,
    prepared.lat,
    prepared.lon,
    prepared.zoom,
    provider === "webgpu" ? "GPU" : "CPU",
  );
  return {
    overlay,
    s2: prepared.images.s2,
    grid_url: grid,
    window: prepared.window,
    lat: prepared.lat,
    lon: prepared.lon,
    finished_at: new Date().toLocaleString(),
    device: provider === "webgpu" ? "GPU (WebGPU)" : "CPU (WebAssembly)",
    models: results,
  };
}
