import express from "express";
import { createServer as createViteServer } from "vite";
import path from "path";
import multer from "multer";
import mongoose from "mongoose";
import { User } from "./src/models/User.ts";

const FASTAPI_URL = process.env.FASTAPI_URL || "http://localhost:8000";

async function startServer() {
  const app = express();
  const PORT = 3000;

  const MONGODB_URI = process.env.MONGODB_URI || "mongodb://localhost:27017/admin";
  
  // Connect to MongoDB
  mongoose.connect(MONGODB_URI)
    .then(() => console.log("Connected to MongoDB successfully"))
    .catch((err) => console.error("MongoDB connection error:", err));


  // Multer setup for file uploads
  const upload = multer({
    storage: multer.memoryStorage(),
    limits: { fileSize: 10 * 1024 * 1024 }, // 10MB limit
  });

  app.use(express.json({ limit: "15mb" }));

  // API routes
  app.get("/api/health", (req, res) => {
    res.json({ status: "ok", server: "express", fastapi_url: FASTAPI_URL });
  });

  // User Data & Image Endpoint (MongoDB)
  app.post("/api/users", upload.single("imageFile"), async (req: any, res: any) => {
    try {
      const { name, email, imageBase64, result } = req.body;
      let imageToSave = imageBase64;
      
      // If uploaded as multipart/form-data with a file named 'imageFile'
      if (req.file) {
        imageToSave = `data:${req.file.mimetype};base64,${req.file.buffer.toString("base64")}`;
      }

      if (!imageToSave) {
         return res.status(400).json({ error: "Image data (imageBase64 or imageFile) is required" });
      }

      const user = new User({
        name,
        email,
        image: imageToSave,
        result
      });

      await user.save();
      res.status(201).json({ message: "User data stored successfully", user });
    } catch (err: any) {
      res.status(500).json({ error: "Failed to store user data", detail: err.message });
    }
  });

  // ── Generic proxy helper for FastAPI endpoints ────────────

  const proxyToFastAPI = (route: string) => {
    app.post(route, async (req, res) => {
      try {
        const response = await fetch(`${FASTAPI_URL}${route}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(req.body),
        });
        const data = await response.json();
        res.status(response.status).json(data);
      } catch (err: any) {
        res.status(502).json({
          error: "Python backend unavailable",
          detail: err?.message || "Could not connect to FastAPI server",
          hint: "Start the Python backend with: python app.py",
        });
      }
    });
  };

  // Phase 1 routes
  proxyToFastAPI("/api/validate");
  proxyToFastAPI("/api/color-analysis");
  proxyToFastAPI("/api/standardize");
  proxyToFastAPI("/api/preprocess");

  // Phase 2 routes
  proxyToFastAPI("/api/enhance");
  proxyToFastAPI("/api/filter");
  proxyToFastAPI("/api/sharpen");
  proxyToFastAPI("/api/segment");
  proxyToFastAPI("/api/phase2");

  // Phase 3 routes
  proxyToFastAPI("/api/features");
  proxyToFastAPI("/api/transforms");
  proxyToFastAPI("/api/compression");
  proxyToFastAPI("/api/phase3");

  // Phase 4 routes
  proxyToFastAPI("/api/classify");
  proxyToFastAPI("/api/explain");
  proxyToFastAPI("/api/phase4");


  // Vite middleware for development
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
    console.log(`FastAPI backend expected at ${FASTAPI_URL}`);
  });
}

startServer();
