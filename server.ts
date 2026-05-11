import express from "express";
import { createServer as createViteServer } from "vite";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json());

  // API Routes
  app.get("/api/health", (req, res) => {
    res.json({ status: "ok", message: "NeuroLite API serving." });
  });

  // Simulated LLM generation streaming endpoint without any external API
  app.post("/api/chat", async (req, res) => {
    let lastMessage: any;
    try {
      const { messages, temperature, maxTokens } = req.body;
      
      if (!messages || !Array.isArray(messages)) {
        return res.status(400).json({ error: "Invalid messages array." });
      }
      
      lastMessage = messages[messages.length - 1];
      
      // Set headers for SSE (Server-Sent Events)
      res.setHeader("Content-Type", "text/event-stream");
      res.setHeader("Cache-Control", "no-cache");
      res.setHeader("Connection", "keep-alive");
      
      let reply = "";
      const lowerInput = lastMessage?.content?.toLowerCase() || "";
      
      if (lowerInput.includes("hello") || lowerInput.includes("hi")) {
        reply = "Hello. I am NeuroLite AI, operating locally. How can I assist you today?\n";
      } else if (lowerInput.includes("architecture") || lowerInput.includes("how do you work")) {
        reply = "I am built using a custom PyTorch decoder-only transformer architecture. My inference engine generates tokens progressively based on attention weights and contextual embeddings.\n\nHere is a brief diagram:\n```\nInput -> Tokenizer -> Multi-Head Self Attention -> FeedForward -> Output\n```\n";
      } else if (lowerInput.includes("code") || lowerInput.includes("python")) {
        reply = "Certainly. Here is an example of my underlying attention mechanism in Python:\n\n```python\nimport torch\nimport torch.nn as nn\nimport math\n\ndef scaled_dot_product(q, k, v, mask=None):\n    d_k = q.size()[-1]\n    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)\n    if mask is not None:\n        scores = scores.masked_fill(mask == 0, -1e9)\n    attention = torch.softmax(scores, dim=-1)\n    return torch.matmul(attention, v)\n```\n";
      } else {
        reply = "I have processed your request. As a local AI model, I am parsing your query through my attention layers. The context provided is being analyzed to generate a relevant response.\n\nYour input length was " + (lastMessage?.content?.length || 0) + " characters. My current state holds stable inference memory.\n";
      }

      const tokens = reply.split(/(?=[ \n])/); // Split by words/spaces to simulate tokenization
      
      // Send token-by-token to simulate real generative inference
      for (const token of tokens) {
        res.write(`data: ${JSON.stringify({ text: token })}\n\n`);
        // Calculate dynamic delay based on temperature to feel realistic
        const baseDelay = 30; // 30ms per token
        const jitter = Math.random() * (temperature * 20 || 0);
        await new Promise(resolve => setTimeout(resolve, baseDelay + jitter));
      }
      
      res.write(`data: [DONE]\n\n`);
      res.end();

    } catch (error) {
      console.error('Chat error:', error);
      res.write(`data: ${JSON.stringify({ error: "Local inference failed." })}\n\n`);
      res.end();
    }
  });

  // Vite middleware for development
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*all', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
