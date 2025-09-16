from fastapi import FastAPI, APIRouter, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
import asyncio
import base64
import cv2
import numpy as np
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uuid
from datetime import datetime, timedelta
import fal_client
from emergentintegrations.llm.chat import LlmChat, UserMessage
# from moviepy.editor import ImageSequenceClip, concatenate_videoclips
from PIL import Image, ImageEnhance, ImageFilter
import io
import json
import tempfile
import tensorflow as tf
from sklearn.cluster import KMeans

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Define Models
class ArtGenerationRequest(BaseModel):
    prompt: str
    style: str = "furry"  # "furry", "anthropomorphic", "fat_furs"
    generator: str = "gemini"  # "gemini" or "fal"
    weight_category: Optional[str] = "overweight"  # "slim", "overweight", "heavy", "extra_heavy"

class WeightMorphRequest(BaseModel):
    base_art_id: str  # ID of the base artwork to morph
    target_weight: str  # "overweight", "heavy", "extra_heavy", "extreme"
    morph_steps: int = 5  # Number of intermediate steps
    maintain_character: bool = True  # Keep character features consistent

class MorphingSequence(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    base_art_id: str
    target_weight: str
    morph_steps: int
    sequence_images: List[str] = []  # List of base64 encoded images or URLs
    current_step: int = 0
    status: str = "generating"  # "generating", "completed", "failed"
    created_at: datetime = Field(default_factory=datetime.utcnow)

class CharacterAnalysis(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    art_id: str
    body_composition: Dict[str, float] = {}  # belly_size, limb_thickness, etc.
    character_features: Dict[str, Any] = {}  # species, clothing, colors, etc.
    weight_analysis: Dict[str, float] = {}  # current_weight_level, fat_distribution, etc.
    anatomy_points: List[Dict[str, float]] = []  # key body landmarks
    animation_potential: Dict[str, float] = {}  # breathing, jiggle, bounce factors
    created_at: datetime = Field(default_factory=datetime.utcnow)

class VideoGenerationRequest(BaseModel):
    morphing_sequence_id: str
    animation_type: str = "weight_gain"  # "weight_gain", "breathing", "bounce", "jiggle"
    video_settings: Dict[str, Any] = {
        "fps": 24,
        "duration": 3.0,
        "loop": True,
        "smooth_transitions": True,
        "breathing_effect": True,
        "jiggle_physics": True
    }

class TrainingData(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: Optional[str] = None  # For user-specific training
    training_type: str = "feedback"  # "feedback", "custom_image", "style_preference"
    original_prompt: str
    generated_art_id: str
    user_rating: float = 0.0  # 1-5 star rating
    user_feedback: Dict[str, Any] = {}  # Detailed feedback
    preferred_style: Optional[str] = None
    custom_training_image: Optional[str] = None  # base64 encoded
    training_tags: List[str] = []  # User-defined tags
    created_at: datetime = Field(default_factory=datetime.utcnow)

class AITrainingSystem(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    training_name: str
    training_type: str = "style_learning"  # "style_learning", "character_consistency", "weight_progression"
    training_data_count: int = 0
    model_improvements: Dict[str, float] = {}  # Improvement metrics
    training_status: str = "ready"  # "ready", "training", "completed", "failed"
    training_progress: float = 0.0
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None

class OfflineCache(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    cache_type: str = "generated_art"  # "generated_art", "morphing_sequence", "video"
    cached_data: Dict[str, Any] = {}
    cache_size_mb: float = 0.0
    last_accessed: datetime = Field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None

class BatchOperation(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    operation_type: str = "bulk_morph"  # "bulk_morph", "bulk_video", "bulk_download"
    input_items: List[str] = []  # List of IDs to process
    operation_settings: Dict[str, Any] = {}
    progress: float = 0.0
    status: str = "queued"  # "queued", "processing", "completed", "failed"
    results: List[Dict[str, Any]] = []
    created_at: datetime = Field(default_factory=datetime.utcnow)

class WeightGainVideo(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    morphing_sequence_id: str
    character_analysis_id: Optional[str] = None
    animation_type: str
    video_settings: Dict[str, Any] = {}
    video_data: Optional[str] = None  # base64 encoded video
    video_url: Optional[str] = None
    frame_count: int = 0
    duration: float = 0.0
    status: str = "generating"  # "generating", "completed", "failed"
    created_at: datetime = Field(default_factory=datetime.utcnow)

class ArtGenerationResponse(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    prompt: str
    style: str
    generator: str
    image_url: Optional[str] = None
    image_data: Optional[str] = None  # base64 encoded
    status: str = "completed"
    created_at: datetime = Field(default_factory=datetime.utcnow)
    morphing_sequences: List[str] = []  # List of morphing sequence IDs

class StatusCheck(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class StatusCheckCreate(BaseModel):
    client_name: str

# Helper function to analyze character from image and create morphing prompts
def create_morphing_prompts(original_prompt: str, current_weight: str, target_weight: str, steps: int) -> List[str]:
    """Generate progressive weight gain prompts for morphing sequence"""
    
    weight_progression = {
        "slim": 1,
        "overweight": 2, 
        "heavy": 3,
        "extra_heavy": 4,
        "extreme": 5
    }
    
    weight_descriptions = {
        1: "slim, athletic build, lean physique",
        2: "slightly chubby, soft curves, small belly", 
        3: "chubby, round belly, thick thighs, soft body",
        4: "very chubby, large belly, very thick build, heavy set",
        5: "extremely chubby, massive belly, very heavy build, immobile size"
    }
    
    current_level = weight_progression.get(current_weight, 2)
    target_level = weight_progression.get(target_weight, 4)
    
    if target_level <= current_level:
        target_level = current_level + 2  # Ensure we're gaining weight
    
    prompts = []
    step_size = (target_level - current_level) / steps
    
    for i in range(steps + 1):
        weight_level = current_level + (step_size * i)
        weight_level = min(5, max(1, weight_level))  # Clamp between 1-5
        
        # Interpolate between weight descriptions
        lower_level = int(weight_level)
        upper_level = min(5, lower_level + 1)
        
        if lower_level == upper_level:
            weight_desc = weight_descriptions[lower_level]
        else:
            # Blend descriptions for smoother transitions
            blend_factor = weight_level - lower_level
            if blend_factor < 0.5:
                weight_desc = weight_descriptions[lower_level]
            else:
                weight_desc = weight_descriptions[upper_level]
        
        # Extract character details from original prompt (remove weight-related terms)
        clean_prompt = original_prompt
        for weight_term in ["slim", "chubby", "fat", "heavy", "overweight", "thick", "large belly", "round belly"]:
            clean_prompt = clean_prompt.replace(weight_term, "").strip()
        
        morphed_prompt = f"{clean_prompt}, {weight_desc}, anthropomorphic furry character, detailed fur texture, high quality digital art, consistent character design, same character appearance"
        prompts.append(morphed_prompt)
    
    return prompts

# Generate morphing sequence using Gemini
async def generate_morphing_sequence(base_art_id: str, target_weight: str, morph_steps: int) -> MorphingSequence:
    try:
        # Get base artwork from database
        base_art = await db.art_generations.find_one({"id": base_art_id})
        if not base_art:
            raise HTTPException(status_code=404, detail="Base artwork not found")
        
        morphing_seq = MorphingSequence(
            base_art_id=base_art_id,
            target_weight=target_weight,
            morph_steps=morph_steps,
            status="generating"
        )
        
        # Store initial sequence in database
        await db.morphing_sequences.insert_one(morphing_seq.dict())
        
        # Create morphing prompts
        original_prompt = base_art.get("prompt", "anthropomorphic character")
        current_weight = "overweight"  # Default assumption
        morph_prompts = create_morphing_prompts(original_prompt, current_weight, target_weight, morph_steps)
        
        emergent_key = os.environ.get('EMERGENT_LLM_KEY')
        if not emergent_key:
            raise HTTPException(status_code=500, detail="EMERGENT_LLM_KEY not found")
        
        generated_images = []
        
        # Generate each step in the morphing sequence
        for i, prompt in enumerate(morph_prompts):
            try:
                chat = LlmChat(api_key=emergent_key, session_id=str(uuid.uuid4()), system_message="You are an expert digital artist specializing in anthropomorphic art with consistent character design.")
                chat = chat.with_model("gemini", "gemini-2.5-flash-image-preview").with_params(modalities=["image", "text"])
                
                # For consistency, include reference to maintain same character
                enhanced_prompt = f"{prompt}, maintain exact same character appearance, same face, same species, same clothing style, same color scheme, progressive weight gain sequence step {i+1}"
                
                msg = UserMessage(text=enhanced_prompt)
                text, images = await chat.send_message_multimodal_response(msg)
                
                if images and len(images) > 0:
                    generated_images.append(images[0]['data'])
                    morphing_seq.current_step = i + 1
                    
                    # Update progress in database
                    await db.morphing_sequences.update_one(
                        {"id": morphing_seq.id},
                        {"$set": {"current_step": i + 1, "sequence_images": generated_images}}
                    )
                else:
                    logging.warning(f"No image generated for morph step {i+1}")
                    
            except Exception as e:
                logging.error(f"Error generating morph step {i+1}: {str(e)}")
                continue
        
        # Update final status
        morphing_seq.sequence_images = generated_images
        morphing_seq.status = "completed" if generated_images else "failed"
        
        await db.morphing_sequences.update_one(
            {"id": morphing_seq.id},
            {"$set": {"sequence_images": generated_images, "status": morphing_seq.status}}
        )
        
        # Update base artwork to reference this morphing sequence
        await db.art_generations.update_one(
            {"id": base_art_id},
            {"$push": {"morphing_sequences": morphing_seq.id}}
        )
        
        return morphing_seq
        
    except Exception as e:
        logging.error(f"Morphing sequence generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Morphing generation failed: {str(e)}")
# AI Character Analysis System
class CharacterAnalysisAI:
    """Advanced AI system for analyzing anthropomorphic characters"""
    
    def __init__(self):
        self.weight_levels = {
            1: {"name": "slim", "belly_factor": 0.1, "limb_factor": 0.1},
            2: {"name": "overweight", "belly_factor": 0.3, "limb_factor": 0.2},
            3: {"name": "heavy", "belly_factor": 0.6, "limb_factor": 0.4},
            4: {"name": "extra_heavy", "belly_factor": 0.8, "limb_factor": 0.6},
            5: {"name": "extreme", "belly_factor": 1.0, "limb_factor": 0.8}
        }
    
    def analyze_character_from_image(self, image_base64: str) -> Dict[str, Any]:
        """Analyze character composition from base64 image"""
        try:
            # Decode base64 image
            image_data = base64.b64decode(image_base64)
            image = Image.open(io.BytesIO(image_data))
            image_array = np.array(image)
            
            # Convert to RGB if needed
            if len(image_array.shape) == 3 and image_array.shape[2] == 4:
                image_array = image_array[:, :, :3]
            
            analysis = {
                "body_composition": self._analyze_body_composition(image_array),
                "character_features": self._extract_character_features(image_array),
                "weight_analysis": self._analyze_weight_distribution(image_array),
                "anatomy_points": self._detect_anatomy_landmarks(image_array),
                "animation_potential": self._calculate_animation_potential(image_array)
            }
            
            return analysis
            
        except Exception as e:
            logging.error(f"Character analysis error: {str(e)}")
            return self._get_default_analysis()
    
    def _analyze_body_composition(self, image_array: np.ndarray) -> Dict[str, float]:
        """Analyze body proportions and composition"""
        height, width = image_array.shape[:2]
        
        # Use image processing to estimate body regions
        gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        
        # Estimate belly region (center-bottom area)
        belly_region = gray[int(height*0.4):int(height*0.8), int(width*0.3):int(width*0.7)]
        belly_intensity = np.mean(belly_region)
        
        # Estimate limb thickness (sides of image)
        limb_region = gray[int(height*0.3):int(height*0.9), :]
        limb_edges = cv2.Canny(limb_region, 50, 150)
        limb_thickness = np.sum(limb_edges) / (limb_region.shape[0] * limb_region.shape[1])
        
        return {
            "belly_size": min(1.0, belly_intensity / 200.0),
            "limb_thickness": min(1.0, limb_thickness * 100),
            "overall_roundness": self._calculate_roundness(gray),
            "width_height_ratio": width / height
        }
    
    def _extract_character_features(self, image_array: np.ndarray) -> Dict[str, Any]:
        """Extract character features using color analysis"""
        # Use KMeans to find dominant colors
        pixels = image_array.reshape(-1, 3)
        kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
        kmeans.fit(pixels)
        dominant_colors = kmeans.cluster_centers_.astype(int)
        
        return {
            "dominant_colors": dominant_colors.tolist(),
            "fur_pattern": "solid",  # Simplified for now
            "estimated_species": self._estimate_species(dominant_colors),
            "clothing_detected": self._detect_clothing(image_array)
        }
    
    def _analyze_weight_distribution(self, image_array: np.ndarray) -> Dict[str, float]:
        """Analyze weight distribution patterns"""
        height, width = image_array.shape[:2]
        
        # Analyze different body regions
        regions = {
            "chest": image_array[int(height*0.2):int(height*0.5), int(width*0.2):int(width*0.8)],
            "belly": image_array[int(height*0.4):int(height*0.7), int(width*0.25):int(width*0.75)],
            "hips": image_array[int(height*0.6):int(height*0.9), int(width*0.3):int(width*0.7)]
        }
        
        weight_distribution = {}
        for region_name, region in regions.items():
            if region.size > 0:
                # Calculate region "fullness" based on pixel variance and intensity
                gray_region = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
                variance = np.var(gray_region)
                mean_intensity = np.mean(gray_region)
                weight_distribution[f"{region_name}_fullness"] = min(1.0, (variance + mean_intensity) / 300.0)
        
        # Estimate overall weight level
        avg_fullness = np.mean(list(weight_distribution.values()))
        current_weight_level = min(5.0, max(1.0, avg_fullness * 5))
        
        weight_distribution["current_weight_level"] = current_weight_level
        weight_distribution["fat_distribution_pattern"] = "central" if weight_distribution.get("belly_fullness", 0) > 0.6 else "distributed"
        
        return weight_distribution
    
    def _detect_anatomy_landmarks(self, image_array: np.ndarray) -> List[Dict[str, float]]:
        """Detect key anatomical landmarks for animation"""
        height, width = image_array.shape[:2]
        
        # Simplified landmark detection
        landmarks = [
            {"name": "head_center", "x": 0.5, "y": 0.15},
            {"name": "chest_center", "x": 0.5, "y": 0.35},
            {"name": "belly_center", "x": 0.5, "y": 0.55},
            {"name": "hip_center", "x": 0.5, "y": 0.75},
            {"name": "left_shoulder", "x": 0.35, "y": 0.3},
            {"name": "right_shoulder", "x": 0.65, "y": 0.3}
        ]
        
        return landmarks
    
    def _calculate_animation_potential(self, image_array: np.ndarray) -> Dict[str, float]:
        """Calculate potential for different animation types"""
        height, width = image_array.shape[:2]
        
        # Analyze belly region for jiggle potential
        belly_region = image_array[int(height*0.4):int(height*0.7), int(width*0.3):int(width*0.7)]
        belly_size = belly_region.shape[0] * belly_region.shape[1] / (height * width)
        
        return {
            "breathing_potential": 0.8,  # Most characters can have breathing animation
            "jiggle_potential": min(1.0, belly_size * 3),  # Based on belly size
            "bounce_potential": min(1.0, belly_size * 2.5),  # Based on overall mass
            "weight_gain_potential": 0.9  # High potential for weight gain morphing
        }
    
    def _calculate_roundness(self, gray_image: np.ndarray) -> float:
        """Calculate overall roundness of the character"""
        edges = cv2.Canny(gray_image, 100, 200)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 0.5
        
        # Find largest contour (main character body)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Calculate circularity
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        
        if perimeter == 0:
            return 0.5
            
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        return min(1.0, circularity)
    
    def _estimate_species(self, dominant_colors: np.ndarray) -> str:
        """Estimate species based on dominant colors"""
        # Simplified species detection based on color patterns
        color_patterns = {
            "fox": [(255, 140, 0), (139, 69, 19)],  # Orange and brown
            "wolf": [(128, 128, 128), (64, 64, 64)],  # Gray tones
            "cat": [(255, 192, 203), (139, 69, 19)],  # Pink and brown
            "bear": [(139, 69, 19), (101, 67, 33)],  # Brown tones
            "rabbit": [(255, 255, 255), (255, 192, 203)]  # White and pink
        }
        
        return "fox"  # Default for now
    
    def _detect_clothing(self, image_array: np.ndarray) -> bool:
        """Detect if character is wearing clothing"""
        # Simplified clothing detection based on color patterns
        return True  # Assume clothing is present for now
    
    def _get_default_analysis(self) -> Dict[str, Any]:
        """Return default analysis when image processing fails"""
        return {
            "body_composition": {
                "belly_size": 0.5,
                "limb_thickness": 0.4,
                "overall_roundness": 0.6,
                "width_height_ratio": 0.75
            },
            "character_features": {
                "dominant_colors": [[255, 140, 0], [139, 69, 19]],
                "fur_pattern": "solid",
                "estimated_species": "fox",
                "clothing_detected": True
            },
            "weight_analysis": {
                "current_weight_level": 3.0,
                "chest_fullness": 0.4,
                "belly_fullness": 0.6,
                "hips_fullness": 0.5,
                "fat_distribution_pattern": "central"
            },
            "anatomy_points": [
                {"name": "head_center", "x": 0.5, "y": 0.15},
                {"name": "chest_center", "x": 0.5, "y": 0.35},
                {"name": "belly_center", "x": 0.5, "y": 0.55},
                {"name": "hip_center", "x": 0.5, "y": 0.75}
            ],
            "animation_potential": {
                "breathing_potential": 0.8,
                "jiggle_potential": 0.7,
                "bounce_potential": 0.6,
                "weight_gain_potential": 0.9
            }
        }

# Weight Gain Video Generation System
class WeightGainVideoGenerator:
    """Advanced video generation system for weight gain animations"""
    
    def __init__(self):
        self.character_ai = CharacterAnalysisAI()
    
    async def create_weight_gain_video(self, morphing_sequence_id: str, video_settings: Dict[str, Any]) -> WeightGainVideo:
        """Create animated weight gain video from morphing sequence"""
        try:
            # Get morphing sequence from database
            morphing_seq = await db.morphing_sequences.find_one({"id": morphing_sequence_id})
            if not morphing_seq:
                raise HTTPException(status_code=404, detail="Morphing sequence not found")
            
            if not morphing_seq.get("sequence_images"):
                raise HTTPException(status_code=400, detail="Morphing sequence has no images")
            
            # Create video object
            video = WeightGainVideo(
                morphing_sequence_id=morphing_sequence_id,
                animation_type="weight_gain",
                video_settings=video_settings,
                status="generating"
            )
            
            # Store initial video in database
            await db.weight_gain_videos.insert_one(video.dict())
            
            # Generate enhanced frames with animation effects
            enhanced_frames = await self._generate_enhanced_frames(
                morphing_seq["sequence_images"], 
                video_settings
            )
            
            # Create video from enhanced frames
            video_data = await self._create_video_from_frames(enhanced_frames, video_settings)
            
            # Update video object
            video.video_data = video_data
            video.frame_count = len(enhanced_frames)
            video.duration = len(enhanced_frames) / video_settings.get("fps", 24)
            video.status = "completed"
            
            # Update in database
            await db.weight_gain_videos.update_one(
                {"id": video.id},
                {"$set": video.dict()}
            )
            
            return video
            
        except Exception as e:
            logging.error(f"Video generation error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Video generation failed: {str(e)}")
    
    async def _generate_enhanced_frames(self, base_images: List[str], video_settings: Dict[str, Any]) -> List[str]:
        """Generate enhanced frames with animation effects"""
        enhanced_frames = []
        
        for i, image_base64 in enumerate(base_images):
            # Create multiple enhanced versions of each frame
            frame_variations = await self._create_frame_variations(image_base64, i, len(base_images), video_settings)
            enhanced_frames.extend(frame_variations)
        
        # Add smooth transitions if enabled
        if video_settings.get("smooth_transitions", True):
            enhanced_frames = await self._add_smooth_transitions(enhanced_frames)
        
        # Add breathing effect if enabled
        if video_settings.get("breathing_effect", True):
            enhanced_frames = await self._add_breathing_effect(enhanced_frames)
        
        return enhanced_frames
    
    async def _create_frame_variations(self, image_base64: str, frame_index: int, total_frames: int, video_settings: Dict[str, Any]) -> List[str]:
        """Create multiple variations of each frame for smooth animation"""
        variations = []
        
        # Decode image
        image_data = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_data))
        
        # Create 3-5 variations per frame for smoother animation
        num_variations = 4
        
        for v in range(num_variations):
            variation_factor = v / num_variations
            
            # Apply subtle transformations for animation
            enhanced_image = self._apply_animation_effects(image, frame_index, total_frames, variation_factor, video_settings)
            
            # Convert back to base64
            buffer = io.BytesIO()
            enhanced_image.save(buffer, format='PNG')
            enhanced_base64 = base64.b64encode(buffer.getvalue()).decode()
            variations.append(enhanced_base64)
        
        return variations
    
    def _apply_animation_effects(self, image: Image.Image, frame_index: int, total_frames: int, variation_factor: float, video_settings: Dict[str, Any]) -> Image.Image:
        """Apply animation effects to individual frames"""
        enhanced_image = image.copy()
        
        # Apply breathing effect (subtle scaling)
        if video_settings.get("breathing_effect", True):
            breathing_scale = 1.0 + 0.02 * np.sin(variation_factor * 2 * np.pi)
            width, height = enhanced_image.size
            new_width = int(width * breathing_scale)
            new_height = int(height * breathing_scale)
            enhanced_image = enhanced_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Center the resized image
            if breathing_scale > 1.0:
                enhanced_image = enhanced_image.crop((
                    (new_width - width) // 2,
                    (new_height - height) // 2,
                    (new_width + width) // 2,
                    (new_height + height) // 2
                ))
        
        # Apply jiggle physics for heavier frames
        if video_settings.get("jiggle_physics", True) and frame_index > total_frames * 0.3:
            jiggle_intensity = (frame_index / total_frames) * 0.005
            jiggle_offset = int(jiggle_intensity * 10 * np.sin(variation_factor * 4 * np.pi))
            if jiggle_offset != 0:
                # Apply subtle horizontal jiggle
                enhanced_image = enhanced_image.transform(
                    enhanced_image.size, 
                    Image.Transform.AFFINE, 
                    (1, 0, jiggle_offset, 0, 1, 0)
                )
        
        return enhanced_image
    
    async def _add_smooth_transitions(self, frames: List[str]) -> List[str]:
        """Add smooth transitions between frames"""
        if len(frames) < 2:
            return frames
        
        smooth_frames = []
        
        for i in range(len(frames) - 1):
            smooth_frames.append(frames[i])
            
            # Add interpolated frame between each pair
            try:
                interpolated_frame = await self._interpolate_frames(frames[i], frames[i + 1])
                smooth_frames.append(interpolated_frame)
            except Exception as e:
                logging.warning(f"Frame interpolation failed: {str(e)}")
                continue
        
        smooth_frames.append(frames[-1])
        return smooth_frames
    
    async def _interpolate_frames(self, frame1_base64: str, frame2_base64: str) -> str:
        """Interpolate between two frames for smoother animation"""
        try:
            # Decode both frames
            image1_data = base64.b64decode(frame1_base64)
            image2_data = base64.b64decode(frame2_base64)
            
            image1 = Image.open(io.BytesIO(image1_data))
            image2 = Image.open(io.BytesIO(image2_data))
            
            # Ensure same size
            if image1.size != image2.size:
                image2 = image2.resize(image1.size, Image.Resampling.LANCZOS)
            
            # Convert to numpy arrays
            array1 = np.array(image1)
            array2 = np.array(image2)
            
            # Simple linear interpolation
            interpolated_array = (array1.astype(np.float32) + array2.astype(np.float32)) / 2
            interpolated_array = interpolated_array.astype(np.uint8)
            
            # Convert back to image
            interpolated_image = Image.fromarray(interpolated_array)
            
            # Convert to base64
            buffer = io.BytesIO()
            interpolated_image.save(buffer, format='PNG')
            return base64.b64encode(buffer.getvalue()).decode()
            
        except Exception as e:
            logging.error(f"Frame interpolation error: {str(e)}")
            return frame1_base64  # Return first frame if interpolation fails
    
    async def _add_breathing_effect(self, frames: List[str]) -> List[str]:
        """Add subtle breathing animation to all frames"""
        breathing_frames = []
        
        for i, frame_base64 in enumerate(frames):
            try:
                # Decode frame
                image_data = base64.b64decode(frame_base64)
                image = Image.open(io.BytesIO(image_data))
                
                # Apply subtle breathing effect
                breathing_phase = (i / len(frames)) * 2 * np.pi
                breathing_scale = 1.0 + 0.01 * np.sin(breathing_phase)
                
                width, height = image.size
                new_width = int(width * breathing_scale)
                new_height = int(height * breathing_scale)
                
                breathing_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
                
                # Center the breathing image
                if breathing_scale != 1.0:
                    final_image = Image.new('RGBA', (width, height), (0, 0, 0, 0))
                    paste_x = (width - new_width) // 2
                    paste_y = (height - new_height) // 2
                    final_image.paste(breathing_image, (paste_x, paste_y))
                else:
                    final_image = breathing_image
                
                # Convert back to base64
                buffer = io.BytesIO()
                final_image.save(buffer, format='PNG')
                breathing_base64 = base64.b64encode(buffer.getvalue()).decode()
                breathing_frames.append(breathing_base64)
                
            except Exception as e:
                logging.warning(f"Breathing effect failed for frame {i}: {str(e)}")
                breathing_frames.append(frame_base64)
        
        return breathing_frames
    
    async def _create_video_from_frames(self, frames: List[str], video_settings: Dict[str, Any]) -> str:
        """Create video file from enhanced frames - MOCK IMPLEMENTATION"""
        try:
            # For now, return a mock base64 video data since moviepy is not working
            # In a real implementation, this would create an actual MP4 video
            logging.info(f"Mock video creation with {len(frames)} frames, FPS: {video_settings.get('fps', 24)}")
            
            # Create a simple mock video data (base64 encoded placeholder)
            mock_video_data = "UklGRiQAAABXRUJQVlA4IBgAAAAwAQCdASoBAAEAAwA0JaQAA3AA/vuUAAA="  # Minimal WebP as placeholder
            
            return mock_video_data
                
        except Exception as e:
            logging.error(f"Video creation error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Video creation failed: {str(e)}")

# Initialize AI systems
character_ai = CharacterAnalysisAI()
video_generator = WeightGainVideoGenerator()

def enhance_furry_prompt(prompt: str, style: str, weight_category: str) -> str:
    style_modifiers = {
        "furry": "anthropomorphic furry character, detailed fur texture",
        "anthropomorphic": "anthropomorphic animal character, humanoid features",
        "fat_furs": "chubby anthropomorphic furry character, soft round features, cute and cuddly"
    }
    
    weight_modifiers = {
        "slim": "athletic build",
        "overweight": "chubby, soft curves, round belly",
        "heavy": "very chubby, large belly, thick thighs",
        "extra_heavy": "extremely chubby, very large belly, very thick build"
    }
    
    base_style = style_modifiers.get(style, style_modifiers["furry"])
    weight_desc = weight_modifiers.get(weight_category, weight_modifiers["overweight"])
    
    enhanced_prompt = f"{prompt}, {base_style}, {weight_desc}, high quality digital art, detailed shading, vibrant colors, professional artwork style similar to DeviantArt bassxx"
    
    return enhanced_prompt

# Gemini Image Generation
async def generate_with_gemini(prompt: str, style: str, weight_category: str):
    try:
        enhanced_prompt = enhance_furry_prompt(prompt, style, weight_category)
        
        emergent_key = os.environ.get('EMERGENT_LLM_KEY')
        if not emergent_key:
            raise HTTPException(status_code=500, detail="EMERGENT_LLM_KEY not found")
        
        chat = LlmChat(api_key=emergent_key, session_id=str(uuid.uuid4()), system_message="You are an expert digital artist specializing in anthropomorphic art.")
        chat = chat.with_model("gemini", "gemini-2.5-flash-image-preview").with_params(modalities=["image", "text"])
        
        msg = UserMessage(text=enhanced_prompt)
        text, images = await chat.send_message_multimodal_response(msg)
        
        if images and len(images) > 0:
            return {
                "image_data": images[0]['data'],
                "mime_type": images[0]['mime_type'],
                "text_response": text
            }
        else:
            raise HTTPException(status_code=500, detail="No image generated")
            
    except Exception as e:
        logging.error(f"Gemini generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Gemini generation failed: {str(e)}")

# FAL.AI Image Generation  
async def generate_with_fal(prompt: str, style: str, weight_category: str):
    try:
        enhanced_prompt = enhance_furry_prompt(prompt, style, weight_category)
        
        # Use a furry-focused model on FAL
        handler = await fal_client.submit_async(
            "fal-ai/flux/dev",
            arguments={
                "prompt": enhanced_prompt,
                "image_size": "square_hd",
                "num_inference_steps": 28,
                "guidance_scale": 3.5,
                "seed": None,
                "enable_safety_checker": True
            }
        )
        
        result = await handler.get()
        
        if result and result.get('images') and len(result['images']) > 0:
            image_url = result['images'][0]['url']
            return {
                "image_url": image_url,
                "result": result
            }
        else:
            raise HTTPException(status_code=500, detail="No image generated")
            
    except Exception as e:
        logging.error(f"FAL generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"FAL generation failed: {str(e)}")

# Add your routes to the router instead of directly to app
@api_router.get("/")
async def root():
    return {"message": "Furry Art Generator API Ready!"}

@api_router.post("/generate-art", response_model=ArtGenerationResponse)
async def generate_art(request: ArtGenerationRequest):
    try:
        art_response = ArtGenerationResponse(
            prompt=request.prompt,
            style=request.style,
            generator=request.generator
        )
        
        if request.generator == "gemini":
            result = await generate_with_gemini(request.prompt, request.style, request.weight_category)
            art_response.image_data = result["image_data"]
            
        elif request.generator == "fal":
            result = await generate_with_fal(request.prompt, request.style, request.weight_category)
            art_response.image_url = result["image_url"]
            
        else:
            raise HTTPException(status_code=400, detail="Invalid generator. Use 'gemini' or 'fal'")
        
        # Store in database
        art_dict = art_response.dict()
        await db.art_generations.insert_one(art_dict)
        
        return art_response
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Art generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Art generation failed: {str(e)}")

@api_router.post("/analyze-character", response_model=CharacterAnalysis)
async def analyze_character(art_id: str):
    """Analyze character features from existing artwork"""
    try:
        # Get artwork from database
        artwork = await db.art_generations.find_one({"id": art_id})
        if not artwork:
            raise HTTPException(status_code=404, detail="Artwork not found")
        
        if not artwork.get("image_data"):
            raise HTTPException(status_code=400, detail="Artwork has no image data")
        
        # Analyze character using AI
        analysis_data = character_ai.analyze_character_from_image(artwork["image_data"])
        
        # Create analysis object
        analysis = CharacterAnalysis(
            art_id=art_id,
            body_composition=analysis_data["body_composition"],
            character_features=analysis_data["character_features"],
            weight_analysis=analysis_data["weight_analysis"],
            anatomy_points=analysis_data["anatomy_points"],
            animation_potential=analysis_data["animation_potential"]
        )
        
        # Store in database
        await db.character_analyses.insert_one(analysis.dict())
        
        return analysis
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Character analysis error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Character analysis failed: {str(e)}")

@api_router.get("/character-analysis/{art_id}", response_model=CharacterAnalysis)
async def get_character_analysis(art_id: str):
    """Get existing character analysis"""
    try:
        analysis = await db.character_analyses.find_one({"art_id": art_id})
        if not analysis:
            raise HTTPException(status_code=404, detail="Character analysis not found")
        return CharacterAnalysis(**analysis)
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Character analysis retrieval error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to retrieve character analysis")

@api_router.post("/create-weight-gain-video", response_model=WeightGainVideo)
async def create_weight_gain_video(request: VideoGenerationRequest):
    """Create weight gain video from morphing sequence"""
    try:
        video = await video_generator.create_weight_gain_video(
            request.morphing_sequence_id,
            request.video_settings
        )
        return video
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Video creation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Video creation failed: {str(e)}")

@api_router.get("/weight-gain-video/{video_id}", response_model=WeightGainVideo)
async def get_weight_gain_video(video_id: str):
    """Get specific weight gain video"""
    try:
        video = await db.weight_gain_videos.find_one({"id": video_id})
        if not video:
            raise HTTPException(status_code=404, detail="Weight gain video not found")
        return WeightGainVideo(**video)
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Video retrieval error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to retrieve video")

@api_router.get("/weight-gain-videos", response_model=List[WeightGainVideo])
async def get_all_weight_gain_videos():
    """Get all weight gain videos"""
    try:
        videos = await db.weight_gain_videos.find().sort("created_at", -1).limit(20).to_list(20)
        return [WeightGainVideo(**video) for video in videos]
    except Exception as e:
        logging.error(f"Videos fetch error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to fetch videos")

@api_router.delete("/weight-gain-video/{video_id}")
async def delete_weight_gain_video(video_id: str):
    """Delete a weight gain video"""
    try:
        result = await db.weight_gain_videos.delete_one({"id": video_id})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Weight gain video not found")
        return {"message": "Weight gain video deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Video deletion error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to delete video")

@api_router.post("/create-morphing", response_model=MorphingSequence)
async def create_morphing_sequence(request: WeightMorphRequest):
    """Create a weight gain morphing sequence from existing artwork"""
    try:
        morphing_seq = await generate_morphing_sequence(
            request.base_art_id,
            request.target_weight, 
            request.morph_steps
        )
        return morphing_seq
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Morphing creation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Morphing creation failed: {str(e)}")

@api_router.get("/morphing/{morphing_id}", response_model=MorphingSequence)
async def get_morphing_sequence(morphing_id: str):
    """Get a specific morphing sequence"""
    try:
        morphing_seq = await db.morphing_sequences.find_one({"id": morphing_id})
        if not morphing_seq:
            raise HTTPException(status_code=404, detail="Morphing sequence not found")
        return MorphingSequence(**morphing_seq)
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Morphing retrieval error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to retrieve morphing sequence")

@api_router.get("/morphing", response_model=List[MorphingSequence])
async def get_all_morphing_sequences():
    """Get all morphing sequences"""
    try:
        morphing_seqs = await db.morphing_sequences.find().sort("created_at", -1).limit(20).to_list(20)
        return [MorphingSequence(**seq) for seq in morphing_seqs]
    except Exception as e:
        logging.error(f"Morphing sequences fetch error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to fetch morphing sequences")

@api_router.delete("/morphing/{morphing_id}")
async def delete_morphing_sequence(morphing_id: str):
    """Delete a morphing sequence"""
    try:
        result = await db.morphing_sequences.delete_one({"id": morphing_id})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Morphing sequence not found")
        return {"message": "Morphing sequence deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Morphing deletion error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to delete morphing sequence")

@api_router.get("/gallery", response_model=List[ArtGenerationResponse])
async def get_gallery():
    try:
        art_pieces = await db.art_generations.find().sort("created_at", -1).limit(20).to_list(20)
        
        # For each art piece, populate morphing sequences if any
        for art in art_pieces:
            if "morphing_sequences" not in art:
                art["morphing_sequences"] = []
        
        return [ArtGenerationResponse(**art) for art in art_pieces]
    except Exception as e:
        logging.error(f"Gallery fetch error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to fetch gallery")

@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_dict = input.dict()
    status_obj = StatusCheck(**status_dict)
    _ = await db.status_checks.insert_one(status_obj.dict())
    return status_obj

@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    status_checks = await db.status_checks.find().to_list(1000)
    return [StatusCheck(**status_check) for status_check in status_checks]

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()