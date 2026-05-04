import { analyzePalm } from "./src/services/geminiService.js";
import fs from "fs";
import { config } from "dotenv";

config({ path: ".env.local" });

async function run() {
  try {
    // Generate a 1x1 black pixel base64 image
    const dummyImage = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFAABAAAAAAAAAAAAAAAAAAAAA//aAAgBAQABPxA=";
    console.log("Testing with dummy image...");
    const res = await analyzePalm(dummyImage);
    console.log("Success:", JSON.stringify(res, null, 2));
  } catch (err) {
    console.error("Failed:", err);
  }
}

run();
