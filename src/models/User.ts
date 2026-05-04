import mongoose from "mongoose";

const UserSchema = new mongoose.Schema({
  name: { type: String, required: false },
  email: { type: String, required: false },
  image: { type: String, required: true }, // Base64 string of the image
  result: { type: mongoose.Schema.Types.Mixed, required: false }, // Store the analysis result
  createdAt: { type: Date, default: Date.now }
});

export const User = mongoose.models.User || mongoose.model("User", UserSchema);
