// =====================================================
// ABCDE Studio — Cloudflare Pages Worker
// Serves the app HTML + handles API routes on same domain
//
// Secrets needed (add in Pages Settings → Environment Variables):
//   DEEPSEEK_API_KEY    — from https://platform.deepseek.com
//   REPLICATE_API_KEY   — from https://replicate.com
//   DASHSCOPE_API_KEY   — from https://dashscope.console.aliyun.com
//   SILICONFLOW_API_KEY — from https://cloud.siliconflow.cn
// =====================================================

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const path = url.pathname;

    // --- Serve static HTML for non-API routes ---
    if (!path.startsWith("/api/")) {
      return env.ASSETS.fetch(request);
    }

    // --- CORS for API routes ---
    if (request.method === "OPTIONS") {
      return new Response(null, {
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Allow-Methods": "POST, OPTIONS",
          "Access-Control-Allow-Headers": "Content-Type",
        },
      });
    }

    if (request.method !== "POST") {
      return jsonResponse({ error: "POST only" }, 405);
    }

    try {
      const body = await request.json();

      // TEXT GENERATION: DeepSeek → SiliconFlow → Aliyun
      if (path === "/api/text") {
        return await tryProviders([
          () => textDeepSeek(env, body),
          () => textSiliconFlow(env, body),
          () => textAliyun(env, body),
        ]);
      }

      // IMAGE GENERATION: SiliconFlow FLUX → Replicate FLUX → Aliyun Wanxiang
      if (path === "/api/image-generate") {
        const quality = body.quality || "fast";
        if (quality === "best") {
          return await tryProviders([
            () => imageGenReplicatePro(env, body),
            () => imageGenSiliconFlow(env, body),
            () => imageGenAliyun(env, body),
          ]);
        }
        return await tryProviders([
          () => imageGenSiliconFlow(env, body),
          () => imageGenReplicate(env, body),
          () => imageGenAliyun(env, body),
        ]);
      }

      // IMAGE EDITING: SiliconFlow img2img → Replicate FLUX → Replicate SDXL → Aliyun Wanx
      if (path === "/api/image-edit") {
        return await tryProviders([
          () => imageEditSiliconFlow(env, body),
          () => imageEditFluxRedux(env, body),
          () => imageEditReplicateSDXL(env, body),
          () => imageEditAliyun(env, body),
        ]);
      }

      // INPAINTING: FLUX-Fill → SDXL Inpaint
      if (path === "/api/inpaint") {
        return await tryProviders([
          () => inpaintFluxFill(env, body),
          () => inpaintSDXL(env, body),
        ]);
      }

      // BACKGROUND REMOVAL
      if (path === "/api/remove-bg") {
        const prediction = await replicateRun(env,
          "lucataco/remove-bg:95fcc2a26d3899cd6c2691c900571aeaea8d1f5e2500a9e6db812584891f7038",
          { image: body.imageUrl }
        );
        return jsonResponse({ imageUrl: prediction.output || "", provider: "replicate" });
      }

      // FACE SWAP
      if (path === "/api/face-swap") {
        const prediction = await replicateRun(env,
          "yan-ops/face_swap:d5900f9ebed33e7ae08a07f17e0d98b4ebc68ab9528571d1f8b395c1e01571af",
          { source_image: body.sourceUrl, target_image: body.targetUrl }
        );
        const imageUrl = Array.isArray(prediction.output) ? prediction.output[0] : prediction.output;
        return jsonResponse({ imageUrl: imageUrl || "", provider: "replicate" });
      }

      // UPSCALE / ENHANCE
      if (path === "/api/upscale") {
        const prediction = await replicateRun(env,
          "nightmareai/real-esrgan:f121d640bd286e1fdc67f9799164c1d5be36ff74576ee11c803ae5b665dd46aa",
          { image: body.imageUrl, scale: body.scale || 2 }
        );
        return jsonResponse({ imageUrl: prediction.output || "", provider: "replicate" });
      }

      // HEALTH CHECK
      if (path === "/api/health") {
        const results = {};
        results.deepseek = await checkProvider(() => textDeepSeek(env, { prompt: "hi", systemPrompt: "Reply OK only" }));
        results.siliconflow = await checkProvider(() => textSiliconFlow(env, { prompt: "hi", systemPrompt: "Reply OK only" }));
        results.aliyun = await checkProvider(() => textAliyun(env, { prompt: "hi", systemPrompt: "Reply OK only" }));
        results.replicate = env.REPLICATE_API_KEY ? "key_set" : "no_key";
        return jsonResponse(results);
      }

      return jsonResponse({ error: "Unknown endpoint: " + path }, 404);

    } catch (err) {
      return jsonResponse({ error: err.message }, 500);
    }
  }
};


// =====================================================
//  TEXT PROVIDERS
// =====================================================

async function textDeepSeek(env, body) {
  const res = await fetch("https://api.deepseek.com/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json", "Authorization": "Bearer " + env.DEEPSEEK_API_KEY },
    body: JSON.stringify({
      model: "deepseek-chat",
      messages: [
        { role: "system", content: body.systemPrompt || "You are a helpful assistant." },
        { role: "user", content: body.prompt }
      ],
      max_tokens: body.maxTokens || 1024,
    }),
  });
  if (!res.ok) throw new Error("DeepSeek error: " + res.status);
  const data = await res.json();
  const text = data.choices?.[0]?.message?.content;
  if (!text) throw new Error("DeepSeek: empty response");
  return jsonResponse({ text, provider: "deepseek" });
}

async function textSiliconFlow(env, body) {
  const res = await fetch("https://api.siliconflow.cn/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json", "Authorization": "Bearer " + env.SILICONFLOW_API_KEY },
    body: JSON.stringify({
      model: "Qwen/Qwen2.5-72B-Instruct",
      messages: [
        { role: "system", content: body.systemPrompt || "You are a helpful assistant." },
        { role: "user", content: body.prompt }
      ],
      max_tokens: body.maxTokens || 1024,
    }),
  });
  if (!res.ok) throw new Error("SiliconFlow error: " + res.status);
  const data = await res.json();
  const text = data.choices?.[0]?.message?.content;
  if (!text) throw new Error("SiliconFlow: empty response");
  return jsonResponse({ text, provider: "siliconflow" });
}

async function textAliyun(env, body) {
  const res = await fetch("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json", "Authorization": "Bearer " + env.DASHSCOPE_API_KEY },
    body: JSON.stringify({
      model: "qwen-plus",
      messages: [
        { role: "system", content: body.systemPrompt || "You are a helpful assistant." },
        { role: "user", content: body.prompt }
      ],
      max_tokens: body.maxTokens || 1024,
    }),
  });
  if (!res.ok) throw new Error("Aliyun error: " + res.status);
  const data = await res.json();
  const text = data.choices?.[0]?.message?.content;
  if (!text) throw new Error("Aliyun: empty response");
  return jsonResponse({ text, provider: "aliyun" });
}


// =====================================================
//  IMAGE GENERATION PROVIDERS
// =====================================================

async function imageGenSiliconFlow(env, body) {
  const res = await fetch("https://api.siliconflow.cn/v1/images/generations", {
    method: "POST",
    headers: { "Content-Type": "application/json", "Authorization": "Bearer " + env.SILICONFLOW_API_KEY },
    body: JSON.stringify({
      model: "black-forest-labs/FLUX.1-schnell",
      prompt: body.prompt,
      image_size: aspectToSiliconFlowSize(body.aspect_ratio || "1:1"),
      num_inference_steps: 4,
    }),
  });
  if (!res.ok) throw new Error("SiliconFlow image error: " + res.status);
  const data = await res.json();
  const imageUrl = data.images?.[0]?.url;
  if (!imageUrl) throw new Error("SiliconFlow: no image returned");
  return jsonResponse({ imageUrl, provider: "siliconflow" });
}

async function imageGenReplicate(env, body) {
  const prediction = await replicateRun(env, "black-forest-labs/flux-schnell",
    { prompt: body.prompt, num_outputs: 1, aspect_ratio: body.aspect_ratio || "1:1" });
  const imageUrl = prediction.output?.[0];
  if (!imageUrl) throw new Error("Replicate: no image returned");
  return jsonResponse({ imageUrl, provider: "replicate" });
}

async function imageGenReplicatePro(env, body) {
  const prediction = await replicateRun(env, "black-forest-labs/flux-1.1-pro", {
    prompt: body.prompt,
    aspect_ratio: body.aspect_ratio || "1:1",
    output_format: "jpg",
    output_quality: 90,
    safety_tolerance: 5,
    prompt_upsampling: true,
  });
  const imageUrl = Array.isArray(prediction.output) ? prediction.output[0] : prediction.output;
  if (!imageUrl) throw new Error("Replicate Pro: no image returned");
  return jsonResponse({ imageUrl, provider: "replicate-pro" });
}

async function imageGenAliyun(env, body) {
  const submitRes = await fetch("https://dashscope.aliyuncs.com/api/v1/services/aigc/text2image/image-synthesis", {
    method: "POST",
    headers: { "Content-Type": "application/json", "Authorization": "Bearer " + env.DASHSCOPE_API_KEY, "X-DashScope-Async": "enable" },
    body: JSON.stringify({ model: "wanx2.1-t2i-turbo", input: { prompt: body.prompt }, parameters: { size: aspectToAliyunSize(body.aspect_ratio || "1:1"), n: 1 } }),
  });
  const submitData = await submitRes.json();
  const taskId = submitData.output?.task_id;
  if (!taskId) throw new Error("Aliyun image: " + (submitData.message || "no task_id"));
  const deadline = Date.now() + 120000;
  while (true) {
    if (Date.now() > deadline) throw new Error("Aliyun image: timeout");
    await new Promise(r => setTimeout(r, 2000));
    const pollRes = await fetch("https://dashscope.aliyuncs.com/api/v1/tasks/" + taskId, { headers: { "Authorization": "Bearer " + env.DASHSCOPE_API_KEY } });
    const pollData = await pollRes.json();
    if (pollData.output?.task_status === "SUCCEEDED") {
      const imageUrl = pollData.output?.results?.[0]?.url || "";
      if (!imageUrl) throw new Error("Aliyun image: no URL");
      return jsonResponse({ imageUrl, provider: "aliyun" });
    }
    if (pollData.output?.task_status === "FAILED") throw new Error("Aliyun image: " + (pollData.output?.message || "failed"));
  }
}


// =====================================================
//  IMAGE EDIT + INPAINTING PROVIDERS
// =====================================================

async function imageEditSiliconFlow(env, body) {
  // SiliconFlow FLUX.1-schnell img2img via image_url
  const res = await fetch("https://api.siliconflow.cn/v1/images/generations", {
    method: "POST",
    headers: { "Content-Type": "application/json", "Authorization": "Bearer " + env.SILICONFLOW_API_KEY },
    body: JSON.stringify({
      model: "black-forest-labs/FLUX.1-schnell",
      prompt: body.prompt,
      image_url: body.imageUrl,
      image_size: aspectToSiliconFlowSize(body.aspect_ratio || "1:1"),
      num_inference_steps: 8,
    }),
  });
  if (!res.ok) throw new Error("SiliconFlow edit error: " + res.status);
  const data = await res.json();
  const imageUrl = data.images?.[0]?.url;
  if (!imageUrl) throw new Error("SiliconFlow edit: no image");
  return jsonResponse({ imageUrl, provider: "siliconflow" });
}

async function imageEditFluxRedux(env, body) {
  // FLUX 1.1 Pro on Replicate — image-to-image editing via prompt
  const prediction = await replicateRun(env,
    "black-forest-labs/flux-1.1-pro-ultra",
    { image: body.imageUrl, prompt: body.prompt, image_prompt_strength: body.strength || 0.65, aspect_ratio: body.aspect_ratio || "1:1" });
  const imageUrl = Array.isArray(prediction.output) ? prediction.output[0] : prediction.output;
  if (!imageUrl) throw new Error("FLUX image edit: no image");
  return jsonResponse({ imageUrl, provider: "replicate-flux" });
}

async function imageEditReplicateSDXL(env, body) {
  // SDXL img2img on Replicate — cheaper fallback
  const prediction = await replicateRun(env,
    "stability-ai/sdxl:7762fd07cf82c948538e41f63f77d685e02b063e37e496e96eefd46c929f9bdc",
    { prompt: body.prompt, image: body.imageUrl, prompt_strength: body.strength || 0.7, num_inference_steps: 30 });
  const imageUrl = Array.isArray(prediction.output) ? prediction.output[prediction.output.length - 1] : prediction.output;
  if (!imageUrl) throw new Error("SDXL edit: no image");
  return jsonResponse({ imageUrl, provider: "replicate-sdxl" });
}

async function imageEditAliyun(env, body) {
  // Aliyun Wanx image edit via DashScope
  const submitRes = await fetch("https://dashscope.aliyuncs.com/api/v1/services/aigc/image2image/image-synthesis", {
    method: "POST",
    headers: { "Content-Type": "application/json", "Authorization": "Bearer " + env.DASHSCOPE_API_KEY, "X-DashScope-Async": "enable" },
    body: JSON.stringify({
      model: "wanx-style-repaint-v1",
      input: { image_url: body.imageUrl, prompt: body.prompt },
      parameters: { n: 1 }
    }),
  });
  const submitData = await submitRes.json();
  const taskId = submitData.output?.task_id;
  if (!taskId) throw new Error("Aliyun edit: " + (submitData.message || "no task_id"));
  const deadline = Date.now() + 120000;
  while (true) {
    if (Date.now() > deadline) throw new Error("Aliyun edit: timeout");
    await new Promise(r => setTimeout(r, 2000));
    const pollRes = await fetch("https://dashscope.aliyuncs.com/api/v1/tasks/" + taskId, { headers: { "Authorization": "Bearer " + env.DASHSCOPE_API_KEY } });
    const pollData = await pollRes.json();
    if (pollData.output?.task_status === "SUCCEEDED") {
      const imageUrl = pollData.output?.results?.[0]?.url || "";
      if (!imageUrl) throw new Error("Aliyun edit: no URL");
      return jsonResponse({ imageUrl, provider: "aliyun" });
    }
    if (pollData.output?.task_status === "FAILED") throw new Error("Aliyun edit: " + (pollData.output?.message || "failed"));
  }
}

async function inpaintFluxFill(env, body) {
  const prediction = await replicateRun(env, "black-forest-labs/flux-fill-pro",
    { image: body.imageUrl, mask: body.maskUrl, prompt: body.prompt || "smooth natural background", num_inference_steps: 28 });
  const imageUrl = Array.isArray(prediction.output) ? prediction.output[0] : prediction.output;
  if (!imageUrl) throw new Error("FLUX-Fill: no image");
  return jsonResponse({ imageUrl, provider: "replicate-flux-fill" });
}

async function inpaintSDXL(env, body) {
  const prediction = await replicateRun(env,
    "stability-ai/stable-diffusion-inpainting:95fcc2a26d3899cd6c2691c900571aeaea8d1f5e2500a9e6db812584891f7038",
    { image: body.imageUrl, mask: body.maskUrl, prompt: body.prompt || "smooth natural background", num_inference_steps: 25 });
  const imageUrl = Array.isArray(prediction.output) ? prediction.output[0] : prediction.output;
  if (!imageUrl) throw new Error("SDXL inpaint: no image");
  return jsonResponse({ imageUrl, provider: "replicate-sdxl-inpaint" });
}


// =====================================================
//  SMART FALLBACK + HELPERS
// =====================================================

async function tryProviders(providers) {
  let lastError = null;
  for (const fn of providers) {
    try { return await fn(); } catch (err) { lastError = err; console.log("Provider failed: " + err.message); }
  }
  return jsonResponse({ error: "All providers failed: " + (lastError?.message || "unknown") }, 502);
}

async function checkProvider(fn) {
  try { await fn(); return "ok"; } catch (e) { return "error: " + e.message; }
}

async function replicateRun(env, model, input) {
  const createRes = await fetch("https://api.replicate.com/v1/predictions", {
    method: "POST",
    headers: { "Content-Type": "application/json", "Authorization": "Bearer " + env.REPLICATE_API_KEY },
    body: JSON.stringify({ version: model.includes(":") ? model.split(":")[1] : undefined, model: model.includes(":") ? undefined : model, input }),
  });
  if (!createRes.ok) throw new Error("Replicate create error: " + createRes.status);
  let prediction = await createRes.json();
  const deadline = Date.now() + 120000;
  while (prediction.status !== "succeeded" && prediction.status !== "failed") {
    if (Date.now() > deadline) throw new Error("Replicate: timeout");
    await new Promise(r => setTimeout(r, 1500));
    const pollRes = await fetch(prediction.urls.get, { headers: { "Authorization": "Bearer " + env.REPLICATE_API_KEY } });
    prediction = await pollRes.json();
  }
  if (prediction.status === "failed") throw new Error("Replicate: " + (prediction.error || "failed"));
  return prediction;
}

function aspectToSiliconFlowSize(r) { return ({ "1:1":"1024x1024","16:9":"1280x720","9:16":"720x1280","4:3":"1024x768","3:4":"768x1024" })[r] || "1024x1024"; }
function aspectToAliyunSize(r) { return ({ "1:1":"1024*1024","16:9":"1280*720","9:16":"720*1280","4:3":"1024*768","3:4":"768*1024" })[r] || "1024*1024"; }
function aspectToWidthHeight(r) { return ({ "1:1":{w:1024,h:1024},"16:9":{w:1280,h:720},"9:16":{w:720,h:1280},"4:3":{w:1024,h:768},"3:4":{w:768,h:1024} })[r] || {w:1024,h:1024}; }

function jsonResponse(data, status = 200) {
  return new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json", "Access-Control-Allow-Origin": "*" } });
}
