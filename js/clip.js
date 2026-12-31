// 瀏覽器端的 Chinese-CLIP 編碼器（transformers.js）。
// 這個 ONNX 模型把文字塔與影像塔合成一個，所以：
//   要文字向量 → 同時餵一張全黑假圖；要圖片向量 → 同時餵一段空字串。
// T 是 transformers.js 模組（瀏覽器從 CDN 載入；Node 測試時從 npm 載入）。

function l2(arr) {
  let s = 0;
  for (const v of arr) s += v * v;
  s = Math.sqrt(s) || 1;
  return Float32Array.from(arr, (v) => v / s);
}

export async function loadClip(T, modelId, { dtype = "q8", maxLength = 52, onProgress } = {}) {
  const opts = { progress_callback: onProgress };
  const [tokenizer, processor, model] = await Promise.all([
    T.AutoTokenizer.from_pretrained(modelId, opts),
    T.AutoProcessor.from_pretrained(modelId, opts),
    T.AutoModel.from_pretrained(modelId, { ...opts, dtype }),
  ]);
  const size = processor.image_processor?.crop_size?.height ?? processor.crop_size?.height ?? 224;
  const blank = new T.Tensor("float32", new Float32Array(3 * size * size), [1, 3, size, size]);

  async function encodeText(text) {
    const t = await tokenizer([text], { padding: true, truncation: true, max_length: maxLength });
    const out = await model({ ...t, pixel_values: blank });
    return l2(out.text_embeds.data);
  }

  async function encodeImage(rawImage) {
    const px = await processor(rawImage);
    const t = await tokenizer([""], { padding: true, truncation: true, max_length: maxLength });
    const out = await model({ ...t, pixel_values: px.pixel_values });
    return l2(out.image_embeds.data);
  }

  return { encodeText, encodeImage };
}
