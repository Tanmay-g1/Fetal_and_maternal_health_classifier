import mongoose from "mongoose";

const patientProfileSchema = new mongoose.Schema({
  user: { type: mongoose.Schema.Types.ObjectId, ref: "User", required: true, unique: true },
  age: Number,
  gestationalWeek: Number,
  gravida: Number,
  para: Number,
  contact: String,
  assignedDoctor: { type: mongoose.Schema.Types.ObjectId, ref: "User" },
  fetalHealthStatus: {
    riskLevel: { type: Number, enum: [1, 2, 3] }, // 1=Normal, 2=Suspect, 3=Pathological
    riskLabel: String,
    assessedBy: { type: mongoose.Schema.Types.ObjectId, ref: "User" },
    assessedAt: Date
  }
}, { timestamps: true });

export default mongoose.model("PatientProfile", patientProfileSchema);
