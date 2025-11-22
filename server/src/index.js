import express from "express";
import mongoose from "mongoose";
import cors from "cors";
import dotenv from "dotenv";
import cookieParser from "cookie-parser";
import path from "path";
import { fileURLToPath } from "url";

// Import all routes using ES Module syntax
import authRoutes from "./routes/auth.js";
import patientRoutes from "./routes/patient.js";
import doctorRoutes from "./routes/doctor.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

dotenv.config();
const app = express();

app.use((req, res, next) => {
  console.log(`Request received for: ${req.method} ${req.originalUrl}`);
  next();
});

// Middleware
app.use(cors({
  origin: [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5500",
    "http://localhost:5500"
  ],
  credentials: true
}));
app.use(express.json());
app.use(cookieParser());
app.use(express.static(path.join(__dirname, "../../public")));

// API Routes
app.get("/api/health", (_req, res) => res.json({ ok: true }));
app.use("/api/auth", authRoutes);
app.use("/api/patient", patientRoutes);
app.use("/api/doctor", doctorRoutes);

app.get("/", (req, res) => {
  res.sendFile(path.join(__dirname, "../../public/minor_project.html"));
});

// Database Connection
const MONGO_URI = process.env.MONGO_URI || "mongodb://127.0.0.1:27017/pregnancy_app";
const PORT = process.env.PORT || 3000;

mongoose.connect(MONGO_URI).then(() => {
  app.listen(PORT, () => console.log(`Server is running on port ${PORT} and connected to MongoDB`));
}).catch(err => {
  console.error("Failed to connect to MongoDB", err);
  process.exit(1);
});
