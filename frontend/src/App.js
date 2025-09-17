import { useState, useEffect } from "react";
import "./App.css";
import axios from "axios";
import { toast } from "./hooks/use-toast";
import { Button } from "./components/ui/button";
import { Input } from "./components/ui/input";
import { Label } from "./components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "./components/ui/select";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "./components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./components/ui/tabs";
import { Badge } from "./components/ui/badge";
import { Separator } from "./components/ui/separator";
import { Slider } from "./components/ui/slider";
import { Progress } from "./components/ui/progress";
import { Switch } from "./components/ui/switch";
import { Alert, AlertDescription } from "./components/ui/alert";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "./components/ui/dialog";
import { 
  Loader2, Sparkles, Zap, Palette, Play, Pause, RotateCcw, TrendingUp, 
  Video, Camera, Download, Eye, Trash2, Star, Upload, Settings, 
  Wifi, WifiOff, Rocket, Brain, Target, CheckCircle, Clock,
  BarChart3, Users, Layers, Gauge, Database, Activity
} from "lucide-react";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

function App() {
  const [prompt, setPrompt] = useState("");
  const [style, setStyle] = useState("fat_furs");
  const [generator, setGenerator] = useState("gemini");
  const [weightCategory, setWeightCategory] = useState("overweight");
  const [loading, setLoading] = useState(false);
  const [generatedArt, setGeneratedArt] = useState(null);
  const [saveToGallery, setSaveToGallery] = useState(true); // New state for gallery saving
  
  // Training system state
  const [trainingInsights, setTrainingInsights] = useState(null);
  const [trainingUploads, setTrainingUploads] = useState([]);
  const [uploadingTraining, setUploadingTraining] = useState(false);
  const [trainingFile, setTrainingFile] = useState(null);
  const [trainingLabels, setTrainingLabels] = useState([]);
  const [trainingAnnotations, setTrainingAnnotations] = useState('');

  // Mature content lock system
  const [matureContentLocked, setMatureContentLocked] = useState(true);
  const [showUnlockModal, setShowUnlockModal] = useState(false);
  const [unlockCode, setUnlockCode] = useState('');
  const [unlockAttempts, setUnlockAttempts] = useState(0);

  // Full view image modal
  const [fullViewImage, setFullViewImage] = useState(null);
  const [showFullView, setShowFullView] = useState(false);

  // Gallery state
  const [gallery, setGallery] = useState([]);
  
  // Enhanced morphing states with new weight categories and body types
  const [morphingLoading, setMorphingLoading] = useState(false);
  const [selectedArtForMorph, setSelectedArtForMorph] = useState(null);
  const [morphTargetWeight, setMorphTargetWeight] = useState("heavy");
  const [morphTargetBodyType, setMorphTargetBodyType] = useState("pear");
  const [morphSteps, setMorphSteps] = useState(5);
  const [progressiveIntensity, setProgressiveIntensity] = useState(1.0);
  const [clothingAware, setClothingAware] = useState(true);
  const [styleConsistency, setStyleConsistency] = useState(true);
  const [activeMorphing, setActiveMorphing] = useState(null);
  const [morphingSequences, setMorphingSequences] = useState([]);
  const [currentMorphFrame, setCurrentMorphFrame] = useState(0);
  const [morphPlaying, setMorphPlaying] = useState(false);
  
  // Enhanced weight and body type data
  const [weightCategories, setWeightCategories] = useState({});
  const [bodyTypes, setBodyTypes] = useState({});
  const [clothingTypes, setClothingTypes] = useState({});
  const [smartAnalysis, setSmartAnalysis] = useState(null);
  const [morphPreview, setMorphPreview] = useState(null);

  useEffect(() => {
    fetchGallery();
    fetchMorphingSequences();
    fetchGeneratedVideos();
    fetchTrainingSessions();
    fetchRenderingPresets();
    fetchWeightCategories();
    fetchBodyTypes();
    fetchClothingTypes();
    loadOfflineCache();
    
    // Set up online/offline detection
    const handleOnline = () => setIsOnline(true);
    const handleOffline = () => setIsOnline(false);
    
    window.addEventListener('online', handleOnline);
    window.addEventListener('offline', handleOffline);
    
    return () => {
      window.removeEventListener('online', handleOnline);
      window.removeEventListener('offline', handleOffline);
    };
  }, []);

  const fetchWeightCategories = async () => {
    try {
      if (isOnline) {
        const response = await axios.get(`${API}/weight-categories`);
        setWeightCategories(response.data.weight_categories);
        localStorage.setItem('weight_categories_cache', JSON.stringify(response.data.weight_categories));
      } else {
        const cached = localStorage.getItem('weight_categories_cache');
        if (cached) {
          setWeightCategories(JSON.parse(cached));
        }
      }
    } catch (error) {
      console.error("Failed to fetch weight categories:", error);
    }
  };

  const fetchBodyTypes = async () => {
    try {
      if (isOnline) {
        const response = await axios.get(`${API}/body-types`);
        setBodyTypes(response.data.body_types);
        localStorage.setItem('body_types_cache', JSON.stringify(response.data.body_types));
      } else {
        const cached = localStorage.getItem('body_types_cache');
        if (cached) {
          setBodyTypes(JSON.parse(cached));
        }
      }
    } catch (error) {
      console.error("Failed to fetch body types:", error);
    }
  };

  const fetchClothingTypes = async () => {
    try {
      if (isOnline) {
        const response = await axios.get(`${API}/clothing-types`);
        setClothingTypes(response.data.clothing_types);
        localStorage.setItem('clothing_types_cache', JSON.stringify(response.data.clothing_types));
      } else {
        const cached = localStorage.getItem('clothing_types_cache');
        if (cached) {
          setClothingTypes(JSON.parse(cached));
        }
      }
    } catch (error) {
      console.error("Failed to fetch clothing types:", error);
    }
  };

  const createSmartAnalysis = async (artId) => {
    setAnalyzingCharacter(true);
    try {
      const response = await axios.post(`${API}/smart-character-analysis?art_id=${artId}`);
      setSmartAnalysis(response.data);
      return response.data;
    } catch (error) {
      console.error("Smart analysis failed:", error);
      alert("Smart character analysis failed. Please try again.");
      return null;
    } finally {
      setAnalyzingCharacter(false);
    }
  };

  const previewMorphBehavior = async (artId) => {
    try {
      const response = await axios.post(`${API}/preview-morph-behavior`, null, {
        params: {
          art_id: artId,
          target_weight: morphTargetWeight,
          target_body_type: morphTargetBodyType
        }
      });
      setMorphPreview(response.data);
    } catch (error) {
      console.error("Morph preview failed:", error);
      alert("Preview generation failed. Please try again.");
    }
  };

  const createEnhancedMorphingSequence = async () => {
    if (!selectedArtForMorph) return;
    
    setMorphingLoading(true);
    try {
      const response = await axios.post(`${API}/create-enhanced-morphing`, {
        base_art_id: selectedArtForMorph.id,
        target_weight: morphTargetWeight,
        target_body_type: morphTargetBodyType,
        morph_steps: morphSteps,
        maintain_character: true,
        clothing_aware: clothingAware,
        style_consistency: styleConsistency,
        progressive_intensity: progressiveIntensity
      });
      
      setActiveMorphing(response.data);
      setCurrentMorphFrame(0);
      fetchMorphingSequences(); // Refresh morphing sequences
      alert(`Enhanced morphing sequence created! Target: ${morphTargetWeight} ${morphTargetBodyType} shape with ${morphSteps} steps.`);
    } catch (error) {
      console.error("Enhanced morphing creation failed:", error);
      alert("Enhanced morphing creation failed. Please try again.");
    } finally {
      setMorphingLoading(false);
    }
  };

  const getWeightCategoryInfo = (category) => {
    return weightCategories[category] || {};
  };

  const getBodyTypeInfo = (bodyType) => {
    return bodyTypes[bodyType] || {};
  };
  
  // Video generation states
  const [videoLoading, setVideoLoading] = useState(false);
  const [selectedMorphForVideo, setSelectedMorphForVideo] = useState(null);
  const [videoSettings, setVideoSettings] = useState({
    fps: 24,
    duration: 3.0,
    loop: true,
    smooth_transitions: true,
    breathing_effect: true,
    jiggle_physics: true
  });
  const [generatedVideos, setGeneratedVideos] = useState([]);
  const [activeVideo, setActiveVideo] = useState(null);
  const [characterAnalysis, setCharacterAnalysis] = useState(null);
  const [analyzingCharacter, setAnalyzingCharacter] = useState(false);
  
  // New enhanced features states
  const [isOnline, setIsOnline] = useState(navigator.onLine);
  const [offlineCache, setOfflineCache] = useState([]);
  const [trainingData, setTrainingData] = useState([]);
  const [trainingLoading, setTrainingLoading] = useState(false);
  const [showFeedbackDialog, setShowFeedbackDialog] = useState(null);
  const [userRating, setUserRating] = useState(5);
  const [userFeedback, setUserFeedback] = useState("");
  const [batchOperations, setBatchOperations] = useState([]);
  const [selectedItems, setSelectedItems] = useState(new Set());
  const [bulkMode, setBulkMode] = useState(false);
  const [pipelineLoading, setPipelineLoading] = useState(false);
  const [customTrainingImage, setCustomTrainingImage] = useState(null);
  const [trainingTags, setTrainingTags] = useState("");
  const [preferredStyle, setPreferredStyle] = useState("fat_furs");
  const [trainingSessions, setTrainingSessions] = useState([]);
  
  // Enhanced states with rendering presets
  const [renderingPresets, setRenderingPresets] = useState([]);
  const [selectedPreset, setSelectedPreset] = useState("octane_ultra");
  const [presetCategory, setPresetCategory] = useState("photorealistic");
  const [showPresetDetails, setShowPresetDetails] = useState(false);
  const [presetSettings, setPresetSettings] = useState({});

  useEffect(() => {
    fetchGallery();
    fetchMorphingSequences();
    fetchGeneratedVideos();
    fetchTrainingSessions();
    fetchRenderingPresets();
    loadOfflineCache();
    
    // Set up online/offline detection
    const handleOnline = () => setIsOnline(true);
    const handleOffline = () => setIsOnline(false);
    
    window.addEventListener('online', handleOnline);
    window.addEventListener('offline', handleOffline);
    
    return () => {
      window.removeEventListener('online', handleOnline);
      window.removeEventListener('offline', handleOffline);
    };
  }, []);

  const fetchRenderingPresets = async () => {
    try {
      if (isOnline) {
        const response = await axios.get(`${API}/rendering-presets`);
        setRenderingPresets(response.data.presets);
        localStorage.setItem('presets_cache', JSON.stringify(response.data.presets));
      } else {
        const cachedPresets = localStorage.getItem('presets_cache');
        if (cachedPresets) {
          setRenderingPresets(JSON.parse(cachedPresets));
        }
      }
    } catch (error) {
      console.error("Failed to fetch rendering presets:", error);
    }
  };

  const generateArtWithPreset = async () => {
    if (!prompt.trim()) return;
    
    setLoading(true);
    try {
      const response = await axios.post(`${API}/generate-art-with-preset`, {
        prompt,
        style,
        generator,
        weight_category: weightCategory,
        mature_content_enabled: !matureContentLocked
      }, {
        params: { rendering_preset: selectedPreset }
      });
      
      setGeneratedArt(response.data);
      
      // Add to gallery if option is enabled
      if (saveToGallery) {
        setGallery(prev => [response.data, ...prev]);
      }
    } catch (error) {
      console.error("Preset art generation failed:", error);
      alert("Art generation failed. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  const createMorphingWithPreset = async () => {
    if (!selectedArtForMorph) return;
    
    setMorphingLoading(true);
    try {
      const response = await axios.post(`${API}/create-morphing-with-preset`, {
        base_art_id: selectedArtForMorph.id,
        target_weight: morphTargetWeight,
        morph_steps: morphSteps,
        maintain_character: true
      }, {
        params: { rendering_preset: selectedPreset }
      });
      
      setActiveMorphing(response.data);
      setCurrentMorphFrame(0);
      fetchMorphingSequences(); // Refresh morphing sequences
      alert("Enhanced morphing sequence created with " + selectedPreset + " preset!");
    } catch (error) {
      console.error("Preset morphing creation failed:", error);
      alert("Morphing creation failed. Please try again.");
    } finally {
      setMorphingLoading(false);
    }
  };

  const createVideoWithPreset = async () => {
    if (!selectedMorphForVideo) return;
    
    setVideoLoading(true);
    try {
      const response = await axios.post(`${API}/create-video-with-preset`, {
        morphing_sequence_id: selectedMorphForVideo.id,
        animation_type: "weight_gain",
        video_settings: videoSettings
      }, {
        params: { rendering_preset: selectedPreset }
      });
      
      setActiveVideo(response.data);
      fetchGeneratedVideos(); // Refresh videos
      alert("Professional video created with " + selectedPreset + " rendering!");
    } catch (error) {
      console.error("Preset video creation failed:", error);
      alert("Video creation failed. Please try again.");
    } finally {
      setVideoLoading(false);
    }
  };

  const getPresetsByCategory = (category) => {
    return renderingPresets.filter(preset => preset.style_category === category);
  };

  const getCurrentPreset = () => {
    return renderingPresets.find(preset => preset.name.toLowerCase().replace(/\s+/g, '_') === selectedPreset) || {};
  };

  // Auto-play morphing animation
  useEffect(() => {
    let interval;
    if (morphPlaying && activeMorphing && activeMorphing.sequence_images.length > 0) {
      interval = setInterval(() => {
        setCurrentMorphFrame(prev => 
          prev >= activeMorphing.sequence_images.length - 1 ? 0 : prev + 1
        );
      }, 800); // Change frame every 800ms
    }
    return () => clearInterval(interval);
  }, [morphPlaying, activeMorphing]);

  // Enhanced fetch functions with offline fallback
  const fetchGallery = async () => {
    try {
      if (isOnline) {
        const response = await axios.get(`${API}/gallery`);
        setGallery(response.data);
        // Cache for offline use
        localStorage.setItem('gallery_cache', JSON.stringify(response.data));
      } else {
        // Load from cache when offline
        const cachedGallery = localStorage.getItem('gallery_cache');
        if (cachedGallery) {
          setGallery(JSON.parse(cachedGallery));
        }
      }
    } catch (error) {
      console.error("Failed to fetch gallery:", error);
    }
  };

  const fetchMorphingSequences = async () => {
    try {
      if (isOnline) {
        const response = await axios.get(`${API}/morphing`);
        setMorphingSequences(response.data);
        localStorage.setItem('morphing_cache', JSON.stringify(response.data));
      } else {
        const cachedMorphing = localStorage.getItem('morphing_cache');
        if (cachedMorphing) {
          setMorphingSequences(JSON.parse(cachedMorphing));
        }
      }
    } catch (error) {
      console.error("Failed to fetch morphing sequences:", error);
    }
  };

  const fetchGeneratedVideos = async () => {
    try {
      if (isOnline) {
        const response = await axios.get(`${API}/weight-gain-videos`);
        setGeneratedVideos(response.data);
        localStorage.setItem('videos_cache', JSON.stringify(response.data));
      } else {
        const cachedVideos = localStorage.getItem('videos_cache');
        if (cachedVideos) {
          setGeneratedVideos(JSON.parse(cachedVideos));
        }
      }
    } catch (error) {
      console.error("Failed to fetch generated videos:", error);
    }
  };

  const fetchTrainingSessions = async () => {
    try {
      if (isOnline) {
        const response = await axios.get(`${API}/training-sessions`);
        setTrainingSessions(response.data);
      }
    } catch (error) {
      console.error("Failed to fetch training sessions:", error);
    }
  };

  const loadOfflineCache = async () => {
    try {
      if (isOnline) {
        const response = await axios.get(`${API}/offline-cache/generated_art`);
        setOfflineCache(response.data);
      }
    } catch (error) {
      console.error("Failed to load offline cache:", error);
    }
  };

  const analyzeCharacter = async (artId) => {
    setAnalyzingCharacter(true);
    try {
      const response = await axios.post(`${API}/analyze-character?art_id=${artId}`);
      setCharacterAnalysis(response.data);
    } catch (error) {
      console.error("Character analysis failed:", error);
      alert("Character analysis failed. Please try again.");
    } finally {
      setAnalyzingCharacter(false);
    }
  };

  // Enhanced functions with offline support and new features
  const submitFeedback = async (artId, rating, feedback) => {
    if (!isOnline) {
      alert("Feedback submission requires internet connection.");
      return;
    }
    
    try {
      await axios.post(`${API}/submit-feedback`, null, {
        params: { art_id: artId, rating, feedback: JSON.stringify(feedback) }
      });
      alert("Thank you for your feedback! This helps improve our AI.");
      setShowFeedbackDialog(null);
    } catch (error) {
      console.error("Feedback submission failed:", error);
      alert("Feedback submission failed. Please try again.");
    }
  };

  const deleteArtwork = async (artId) => {
    if (!confirm("Are you sure you want to delete this artwork? This action cannot be undone.")) {
      return;
    }
    
    try {
      await axios.delete(`${API}/art/${artId}`);
      fetchGallery(); // Refresh gallery
      fetchMorphingSequences(); // Refresh morphing sequences
      alert("Artwork deleted successfully.");
    } catch (error) {
      console.error("Delete failed:", error);
      alert("Delete failed. Please try again.");
    }
  };

  const downloadItem = async (itemType, itemId, filename) => {
    try {
      const response = await axios.get(`${API}/download/${itemType}/${itemId}`);
      const data = response.data;
      
      if (data.data || data.url) {
        // Create download link
        const link = document.createElement('a');
        if (data.data) {
          // Base64 data
          const blob = new Blob([atob(data.data)], { type: data.content_type });
          link.href = URL.createObjectURL(blob);
        } else {
          // URL
          link.href = data.url;
        }
        link.download = filename || data.filename || `download_${itemId}`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
      }
    } catch (error) {
      console.error("Download failed:", error);
      alert("Download failed. Please try again.");
    }
  };

  const createMorphingSequence = async () => {
    if (!selectedArtForMorph) return;
    
    setMorphingLoading(true);
    try {
      const response = await axios.post(`${API}/create-morphing`, {
        base_art_id: selectedArtForMorph.id,
        target_weight: morphTargetWeight,
        morph_steps: morphSteps,
        maintain_character: true
      });
      
      setActiveMorphing(response.data);
      setCurrentMorphFrame(0);
      fetchMorphingSequences(); // Refresh morphing sequences
      alert("Morphing sequence created! Check the results below.");
    } catch (error) {
      console.error("Morphing creation failed:", error);
      alert("Morphing creation failed. Please try again.");
    } finally {
      setMorphingLoading(false);
    }
  };

  const generateArt = async () => {
    if (!prompt.trim()) return;
    
    setLoading(true);
    try {
      const response = await axios.post(`${API}/generate-art`, {
        prompt,
        style,
        generator,
        weight_category: weightCategory,
        mature_content_enabled: !matureContentLocked
      });
      
      setGeneratedArt(response.data);
      
      // Add to gallery if option is enabled
      if (saveToGallery) {
        setGallery(prev => [response.data, ...prev]);
      }
    } catch (error) {
      console.error("Art generation failed:", error);
      alert("Art generation failed. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  const createWeightGainVideo = async () => {
    if (!selectedMorphForVideo) return;
    
    setVideoLoading(true);
    try {
      const response = await axios.post(`${API}/create-weight-gain-video`, {
        morphing_sequence_id: selectedMorphForVideo.id,
        animation_type: "weight_gain",
        video_settings: videoSettings
      });
      
      setActiveVideo(response.data);
      // Parse the new video data
      if (response.data.video_data) {
        parseVideoData(response.data.video_data);
      }
      fetchGeneratedVideos(); // Refresh videos
      alert("Weight gain video created! Check the results below.");
    } catch (error) {
      console.error("Video creation failed:", error);
      alert("Video creation failed. Please try again.");
    } finally {
      setVideoLoading(false);
    }
  };

  // Enhanced video player state
  const [videoFrameIndex, setVideoFrameIndex] = useState(0);
  const [videoPlaying, setVideoPlaying] = useState(false);
  const [videoFrames, setVideoFrames] = useState([]);
  const [videoDuration, setVideoDuration] = useState(0);
  const [videoFps, setVideoFps] = useState(24);

  // Auto-play video animation
  useEffect(() => {
    let interval;
    if (videoPlaying && videoFrames.length > 0) {
      interval = setInterval(() => {
        setVideoFrameIndex(prev => 
          prev >= videoFrames.length - 1 ? 0 : prev + 1
        );
      }, 1000 / videoFps); // Use actual FPS
    }
    return () => clearInterval(interval);
  }, [videoPlaying, videoFrames, videoFps]);

  const parseVideoData = (videoData) => {
    try {
      // Try to parse as JSON (our new format)
      const decoded = atob(videoData);
      const videoInfo = JSON.parse(decoded);
      
      if (videoInfo.frames && Array.isArray(videoInfo.frames)) {
        setVideoFrames(videoInfo.frames);
        setVideoDuration(videoInfo.duration || 0);
        setVideoFps(videoInfo.fps || 24);
        return true;
      }
    } catch (e) {
      // If parsing fails, treat as single frame
      setVideoFrames([videoData]);
      setVideoDuration(1);
      setVideoFps(1);
      return false;
    }
    return false;
  };

  const renderVideoPlayer = (video) => {
    if (!video || !video.video_data) {
      return (
        <div className="w-full h-64 bg-gray-800 rounded-lg flex items-center justify-center">
          <div className="text-center">
            <Video className="w-12 h-12 text-blue-400/50 mx-auto mb-2" />
            <p className="text-blue-300/70">No video data available</p>
          </div>
        </div>
      );
    }

    // Parse video data when video changes
    if (video.id !== activeVideo?.id) {
      parseVideoData(video.video_data);
    }

    if (videoFrames.length === 0) {
      return (
        <div className="w-full h-64 bg-gray-800 rounded-lg flex items-center justify-center">
          <div className="text-center">
            <Loader2 className="w-12 h-12 text-purple-400 animate-spin mx-auto mb-2" />
            <p className="text-blue-300/70">Loading video frames...</p>
          </div>
        </div>
      );
    }

    return (
      <div className="space-y-4">
        <div className="relative">
          <img 
            src={`data:image/png;base64,${videoFrames[videoFrameIndex]}`}
            alt={`Video frame ${videoFrameIndex + 1}`}
            className="w-full h-auto rounded-lg shadow-lg"
          />
          <div className="absolute bottom-2 right-2 bg-black/70 text-white px-2 py-1 rounded text-sm">
            Frame {videoFrameIndex + 1}/{videoFrames.length}
          </div>
          {videoFrames.length > 1 && (
            <div className="absolute top-2 left-2 bg-green-600/80 text-white px-2 py-1 rounded text-xs">
              Weight Gain Animation
            </div>
          )}
        </div>
        
        {videoFrames.length > 1 && (
          <div className="space-y-3">
            <div className="flex items-center space-x-3">
              <Button
                size="sm"
                onClick={() => setVideoPlaying(!videoPlaying)}
                className="bg-purple-600 hover:bg-purple-700"
              >
                {videoPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
              </Button>
              <Button
                size="sm"
                onClick={() => {
                  setVideoFrameIndex(0);
                  setVideoPlaying(false);
                }}
                variant="outline"
                className="border-purple-500/30 text-purple-200 hover:bg-purple-600/20"
              >
                <RotateCcw className="w-4 h-4" />
              </Button>
              <div className="text-purple-200 text-sm flex-1">
                {videoDuration > 0 && (
                  <span>Duration: {videoDuration.toFixed(1)}s • FPS: {videoFps}</span>
                )}
              </div>
            </div>
            
            <div className="space-y-2">
              <Slider
                value={[videoFrameIndex]}
                onValueChange={(value) => {
                  setVideoFrameIndex(value[0]);
                  setVideoPlaying(false);
                }}
                max={videoFrames.length - 1}
                min={0}
                step={1}
                className="w-full"
              />
              <div className="flex justify-between text-xs text-purple-300/70">
                <span>Start</span>
                <span>{videoFrames.length} frames</span>
                <span>End</span>
              </div>
            </div>
          </div>
        )}
      </div>
    );
  };

  // Auto-play video animation
  useEffect(() => {
    let interval;
    if (videoPlaying && videoFrames.length > 0) {
      interval = setInterval(() => {
        setVideoFrameIndex(prev => 
          prev >= videoFrames.length - 1 ? 0 : prev + 1
        );
      }, 1000 / videoFps); // Use actual FPS
    }
    return () => clearInterval(interval);
  }, [videoPlaying, videoFrames, videoFps]);

  // Updated image rendering with action buttons
  const renderImage = (art, showActions = true) => {
    const imageData = art.image_data || art.image_url;
    if (!imageData) return null;

    const imageSrc = art.image_data 
      ? `data:image/png;base64,${art.image_data}`
      : art.image_url;

    return (
      <div className="relative group">
        <img 
          src={imageSrc} 
          alt={art.prompt || "Generated art"}
          className="w-full h-auto rounded-lg shadow-lg cursor-pointer hover:shadow-xl transition-shadow"
          onClick={() => openFullView(art)}
        />
        
        {showActions && (
          <div className="absolute inset-0 bg-black/50 opacity-0 group-hover:opacity-100 transition-opacity rounded-lg flex items-center justify-center">
            <div className="flex space-x-2">
              <Button
                size="sm"
                onClick={(e) => {
                  e.stopPropagation();
                  openFullView(art);
                }}
                className="bg-blue-600 hover:bg-blue-700 text-white"
              >
                <Eye className="w-4 h-4 mr-1" />
                View
              </Button>
              <Button
                size="sm"
                onClick={(e) => {
                  e.stopPropagation();
                  saveImageToDevice(art);
                }}
                className="bg-green-600 hover:bg-green-700 text-white"
              >
                <Download className="w-4 h-4 mr-1" />
                Save
              </Button>
              <Button
                size="sm"
                onClick={(e) => {
                  e.stopPropagation();
                  uploadImageForTraining(art);
                }}
                className="bg-purple-600 hover:bg-purple-700 text-white"
              >
                <Upload className="w-4 h-4 mr-1" />
                Train
              </Button>
            </div>
          </div>
        )}
        
        {/* Quick action buttons for mobile */}
        <div className="absolute top-2 right-2 flex space-x-1 opacity-80 md:opacity-0 md:group-hover:opacity-100 transition-opacity">
          <Button
            size="sm"
            variant="outline"
            onClick={(e) => {
              e.stopPropagation();
              saveImageToDevice(art);
            }}
            className="bg-white/20 border-white/30 text-white hover:bg-white/30 p-1 h-8 w-8"
          >
            <Download className="w-3 h-3" />
          </Button>
          <Button
            size="sm"
            variant="outline"
            onClick={(e) => {
              e.stopPropagation();
              uploadImageForTraining(art);
            }}
            className="bg-white/20 border-white/30 text-white hover:bg-white/30 p-1 h-8 w-8"
          >
            <Upload className="w-3 h-3" />
          </Button>
        </div>
      </div>
    );
  };

  const renderMorphingPlayer = (morphSeq) => {
    if (!morphSeq || !morphSeq.sequence_images || morphSeq.sequence_images.length === 0) {
      return <div className="text-center text-blue-300/70">No morphing sequence available</div>;
    }

    return (
      <div className="space-y-4">
        <div className="relative">
          <img 
            src={`data:image/png;base64,${morphSeq.sequence_images[currentMorphFrame]}`}
            alt={`Morph frame ${currentMorphFrame + 1}`}
            className="w-full h-auto rounded-lg shadow-lg"
          />
          <div className="absolute bottom-2 right-2 bg-black/70 text-white px-2 py-1 rounded text-sm">
            Frame {currentMorphFrame + 1}/{morphSeq.sequence_images.length}
          </div>
        </div>
        
        <div className="space-y-2">
          <div className="flex items-center space-x-2">
            <Button
              size="sm"
              onClick={() => setMorphPlaying(!morphPlaying)}
              className="bg-blue-600 hover:bg-blue-700"
            >
              {morphPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
            </Button>
            <Button
              size="sm"
              onClick={() => setCurrentMorphFrame(0)}
              variant="outline"
              className="border-blue-500/30 text-blue-200 hover:bg-blue-600/20"
            >
              <RotateCcw className="w-4 h-4" />
            </Button>
            <span className="text-blue-200 text-sm flex-1">
              Weight gain sequence: {morphSeq.target_weight}
            </span>
          </div>
          
          <Slider
            value={[currentMorphFrame]}
            onValueChange={(value) => setCurrentMorphFrame(value[0])}
            max={morphSeq.sequence_images.length - 1}
            min={0}
            step={1}
            className="w-full"
          />
        </div>
      </div>
    );
  };

  // Mature content lock functions
  const handleUnlockCode = () => {
    const correctCode = 'londenxme';
    if (unlockCode === correctCode) {
      setMatureContentLocked(false);
      setShowUnlockModal(false);
      setUnlockCode('');
      setUnlockAttempts(0);
      toast({
        title: "Mature Content Unlocked",
        description: "Adult content mode is now active",
      });
    } else {
      setUnlockAttempts(prev => prev + 1);
      setUnlockCode('');
      toast({
        title: "Invalid Code",
        description: `Incorrect unlock code. Attempts: ${unlockAttempts + 1}/3`,
        variant: "destructive",
      });
      
      if (unlockAttempts >= 2) {
        setShowUnlockModal(false);
        setUnlockAttempts(0);
        toast({
          title: "Access Denied",
          description: "Too many failed attempts. Try again later.",
          variant: "destructive",
        });
      }
    }
  };

  const lockMatureContent = () => {
    setMatureContentLocked(true);
    toast({
      title: "Switched to Teen Mode",
      description: "Content filters are now active",
    });
  };

  // Full view and save/upload functions
  const openFullView = (art) => {
    setFullViewImage(art);
    setShowFullView(true);
  };

  const closeFullView = () => {
    setFullViewImage(null);
    setShowFullView(false);
  };

  const saveImageToDevice = async (art) => {
    try {
      const imageData = art.image_data || art.image_url;
      if (!imageData) {
        toast({
          title: "Save Failed",
          description: "No image data available",
          variant: "destructive",
        });
        return;
      }

      // Create download link
      let downloadUrl;
      let filename = `furgen_art_${art.id || Date.now()}.png`;

      if (art.image_data) {
        // Base64 data
        downloadUrl = `data:image/png;base64,${art.image_data}`;
      } else {
        // URL data - we'll need to fetch and convert
        try {
          const response = await fetch(art.image_url);
          const blob = await response.blob();
          downloadUrl = URL.createObjectURL(blob);
        } catch (error) {
          downloadUrl = art.image_url;
        }
      }

      // Create and trigger download
      const link = document.createElement('a');
      link.href = downloadUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);

      // Clean up object URL if created
      if (downloadUrl.startsWith('blob:')) {
        URL.revokeObjectURL(downloadUrl);
      }

      toast({
        title: "Image Saved",
        description: `Saved as ${filename}`,
      });
    } catch (error) {
      console.error('Save failed:', error);
      toast({
        title: "Save Failed",
        description: "Could not save image to device",
        variant: "destructive",
      });
    }
  };

  const uploadImageForTraining = (art) => {
    try {
      const imageData = art.image_data;
      if (!imageData) {
        toast({
          title: "Upload Failed",
          description: "No image data available for training",
          variant: "destructive",
        });
        return;
      }

      // Set the training file data and switch to training tab
      setTrainingFile({
        name: `furgen_art_${art.id}.png`,
        size: Math.round(imageData.length * 0.75), // Approximate size from base64
        type: 'image/png'
      });

      // Pre-fill training data
      setTrainingLabels(['weight_gain', 'character_consistency']);
      setTrainingAnnotations(`Generated art: ${art.prompt.substring(0, 100)}...`);

      // Switch to training tab
      const trainingTab = document.querySelector('[value="training"]');
      if (trainingTab) {
        trainingTab.click();
      }

      toast({
        title: "Ready for Training Upload",
        description: "Image prepared for AI training. Review and upload in the Training tab.",
      });
    } catch (error) {
      console.error('Training upload preparation failed:', error);
      toast({
        title: "Upload Preparation Failed",
        description: "Could not prepare image for training",
        variant: "destructive",
      });
    }
  };

  const addToGallery = (art) => {
    try {
      // Check if the image is already in gallery
      const alreadyInGallery = gallery.some(galleryItem => 
        galleryItem.id === art.id || 
        (galleryItem.prompt === art.prompt && galleryItem.generator === art.generator)
      );

      if (alreadyInGallery) {
        toast({
          title: "Already in Gallery",
          description: "This image is already saved in your gallery",
        });
        return;
      }

      // Add to gallery
      setGallery(prev => [art, ...prev]);
      
      toast({
        title: "Added to Gallery",
        description: "Image successfully saved to your gallery",
      });
    } catch (error) {
      console.error('Failed to add to gallery:', error);
      toast({
        title: "Gallery Save Failed",
        description: "Could not add image to gallery",
        variant: "destructive",
      });
    }
  };

  const removeFromGallery = (artIndex) => {
    try {
      setGallery(prev => prev.filter((_, index) => index !== artIndex));
      toast({
        title: "Removed from Gallery",
        description: "Image removed from your gallery",
      });
    } catch (error) {
      console.error('Failed to remove from gallery:', error);
      toast({
        title: "Remove Failed",
        description: "Could not remove image from gallery",
        variant: "destructive",
      });
    }
  };

  // Training system functions
  const loadTrainingInsights = async () => {
    try {
      const response = await fetch(`${BACKEND_URL}/api/training/insights`);
      if (response.ok) {
        const data = await response.json();
        setTrainingInsights(data.insights);
      }
    } catch (error) {
      console.error('Failed to load training insights:', error);
    }
  };

  const uploadTrainingContent = async () => {
    if (!trainingFile) {
      alert('Please select a file to upload');
      return;
    }

    setUploadingTraining(true);
    try {
      // Convert file to base64
      const reader = new FileReader();
      reader.onload = async (e) => {
        const base64Data = e.target.result.split(',')[1];
        
        const uploadData = {
          content_data: base64Data,
          upload_type: trainingFile.type.startsWith('video/') ? 'video' : 'image',
          training_labels: trainingLabels,
          user_annotations: {
            description: trainingAnnotations,
            file_name: trainingFile.name,
            file_size: trainingFile.size
          }
        };

        const response = await fetch(`${BACKEND_URL}/api/training/upload`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify(uploadData),
        });

        if (response.ok) {
          const result = await response.json();
          toast({
            title: "Training Upload Successful",
            description: `Quality score: ${result.training_quality.toFixed(2)} - ${result.message}`,
          });
          
          // Reset form
          setTrainingFile(null);
          setTrainingLabels([]);
          setTrainingAnnotations('');
          
          // Reload insights
          loadTrainingInsights();
        } else {
          throw new Error('Upload failed');
        }
      };
      reader.readAsDataURL(trainingFile);
    } catch (error) {
      console.error('Training upload failed:', error);
      toast({
        title: "Upload Failed",
        description: "Failed to upload training content. Please try again.",
        variant: "destructive",
      });
    } finally {
      setUploadingTraining(false);
    }
  };

  const generateWithTrainingEnhancement = async () => {
    if (!prompt.trim()) {
      alert('Please enter a prompt');
      return;
    }

    setLoading(true);
    try {
      const response = await fetch(`${BACKEND_URL}/api/training/enhance-generation`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          prompt,
          style,
          generator,
          weight_category: weightCategory,
        }),
      });

      if (response.ok) {
        const result = await response.json();
        setGeneratedArt(result);
        
        // Add to gallery
        setGallery(prev => [result, ...prev]);
        
        toast({
          title: "Training-Enhanced Generation Complete",
          description: "Art generated using advanced AI training insights",
        });
      } else {
        throw new Error('Generation failed');
      }
    } catch (error) {
      console.error('Training-enhanced generation failed:', error);
      toast({
        title: "Generation Failed",
        description: "Failed to generate training-enhanced art",
        variant: "destructive",
      });
    } finally {
      setLoading(false);
    }
  };

  const toggleTrainingLabel = (label) => {
    setTrainingLabels(prev => 
      prev.includes(label) 
        ? prev.filter(l => l !== label)
        : [...prev, label]
    );
  };

  // Load training insights on component mount
  useEffect(() => {
    loadTrainingInsights();
  }, []);

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-950 via-slate-900 to-indigo-950">
      {/* Cyber Grid Background */}
      <div className="absolute inset-0 opacity-20">
        <div className="w-full h-full" style={{
          backgroundImage: `url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Cpath d='M0 0h100v100H0z' fill='none'/%3E%3Cpath d='M0 20h100M0 40h100M0 60h100M0 80h100M20 0v100M40 0v100M60 0v100M80 0v100' stroke='%23334155' stroke-width='0.5' opacity='0.3'/%3E%3C/svg%3E")`
        }}></div>
      </div>
      
      <div className="relative z-10">
        {/* Header with Wolf Logo */}
        <header className="bg-black/40 backdrop-blur-lg border-b border-blue-500/30">
          <div className="container mx-auto px-6 py-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center space-x-4">
                <div className="w-16 h-16 bg-gradient-to-br from-blue-400 to-cyan-300 rounded-lg flex items-center justify-center shadow-lg shadow-blue-500/50">
                  <span className="text-2xl font-bold text-white">G</span>
                </div>
                <div>
                  <h1 className="text-3xl font-bold bg-gradient-to-r from-blue-400 via-cyan-300 to-blue-200 bg-clip-text text-transparent">
                    FurGen Studio
                  </h1>
                  <p className="text-blue-200/80 text-sm">Advanced Anthropomorphic Art Generator with Weight Morphing</p>
                </div>
              </div>
              
              {/* Mature Content Settings */}
              <div className="flex items-center space-x-4">
                {matureContentLocked ? (
                  <div className="bg-orange-900/20 border border-orange-500/30 rounded-lg px-4 py-2">
                    <div className="flex items-center space-x-2">
                      <div className="w-2 h-2 bg-orange-400 rounded-full animate-pulse"></div>
                      <div className="text-sm">
                        <span className="text-orange-300 font-semibold">Teen Mode: Active</span>
                        <p className="text-orange-200/70 text-xs">Content filters enabled</p>
                      </div>
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => setShowUnlockModal(true)}
                        className="ml-2 border-orange-500/30 text-orange-200 hover:bg-orange-600/20"
                      >
                        Unlock
                      </Button>
                    </div>
                  </div>
                ) : (
                  <div className="bg-green-900/20 border border-green-500/30 rounded-lg px-4 py-2">
                    <div className="flex items-center space-x-2">
                      <div className="w-2 h-2 bg-green-400 rounded-full animate-pulse"></div>
                      <div className="text-sm">
                        <span className="text-green-300 font-semibold">Mature Content: Enabled</span>
                        <p className="text-green-200/70 text-xs">Safety filters disabled for adult users</p>
                      </div>
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={lockMatureContent}
                        className="ml-2 border-green-500/30 text-green-200 hover:bg-green-600/20"
                      >
                        Lock
                      </Button>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        </header>

        <div className="container mx-auto px-6 py-8">
          <Tabs defaultValue="generator" className="w-full">
            <TabsList className="grid w-full grid-cols-6 bg-black/40 backdrop-blur-lg border border-blue-500/30">
              <TabsTrigger value="generator" className="data-[state=active]:bg-blue-600/50 data-[state=active]:text-blue-100">
                <Sparkles className="w-4 h-4 mr-2" />
                Art Generator
              </TabsTrigger>
              <TabsTrigger value="presets" className="data-[state=active]:bg-blue-600/50 data-[state=active]:text-blue-100">
                <Settings className="w-4 h-4 mr-2" />
                Render Presets
              </TabsTrigger>
              <TabsTrigger value="morphing" className="data-[state=active]:bg-blue-600/50 data-[state=active]:text-blue-100">
                <TrendingUp className="w-4 h-4 mr-2" />
                Weight Morphing
              </TabsTrigger>
              <TabsTrigger value="video" className="data-[state=active]:bg-blue-600/50 data-[state=active]:text-blue-100">
                <Video className="w-4 h-4 mr-2" />
                Video Maker
              </TabsTrigger>
              <TabsTrigger value="training" className="data-[state=active]:bg-blue-600/50 data-[state=active]:text-blue-100">
                <Brain className="w-4 h-4 mr-2" />
                AI Training
              </TabsTrigger>
              <TabsTrigger value="gallery" className="data-[state=active]:bg-blue-600/50 data-[state=active]:text-blue-100">
                <Palette className="w-4 h-4 mr-2" />
                Gallery
              </TabsTrigger>
            </TabsList>

            <TabsContent value="generator" className="mt-8">
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
                {/* Generation Controls */}
                <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl">
                  <CardHeader className="pb-4">
                    <CardTitle className="flex items-center text-blue-100">
                      <Zap className="w-5 h-5 mr-2 text-yellow-400" />
                      Create Your Art
                    </CardTitle>
                    <CardDescription className="text-blue-200/70">
                      Describe your anthropomorphic character and let AI bring it to life
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-6">
                    <div className="space-y-2">
                      <Label htmlFor="prompt" className="text-blue-200">Art Description</Label>
                      <Input
                        id="prompt"
                        placeholder="e.g., A friendly wolf character in a cozy sweater..."
                        value={prompt}
                        onChange={(e) => setPrompt(e.target.value)}
                        className="bg-slate-800/50 border-blue-500/30 text-blue-100 placeholder:text-blue-300/50 focus:border-blue-400"
                      />
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <div className="space-y-2">
                        <Label className="text-blue-200">Art Style</Label>
                        <Select value={style} onValueChange={setStyle}>
                          <SelectTrigger className="bg-slate-800/50 border-blue-500/30 text-blue-100">
                            <SelectValue placeholder="Select style">
                              {style === "fat_furs" ? "Fat Furs" : style === "furry" ? "Classic Furry" : "Anthropomorphic"}
                            </SelectValue>
                          </SelectTrigger>
                          <SelectContent className="bg-slate-800 border-blue-500/30">
                            <SelectItem value="fat_furs">Fat Furs</SelectItem>
                            <SelectItem value="furry">Classic Furry</SelectItem>
                            <SelectItem value="anthropomorphic">Anthropomorphic</SelectItem>
                          </SelectContent>
                        </Select>
                      </div>

                      <div className="space-y-2">
                        <Label className="text-blue-200">Body Type</Label>
                        <Select value={weightCategory} onValueChange={setWeightCategory}>
                          <SelectTrigger className="bg-slate-800/50 border-blue-500/30 text-blue-100">
                            <SelectValue placeholder="Select body type">
                              {weightCategory.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase())}
                            </SelectValue>
                          </SelectTrigger>
                          <SelectContent className="bg-slate-800 border-blue-500/30">
                            <SelectItem value="slim">Slim</SelectItem>
                            <SelectItem value="overweight">Overweight</SelectItem>
                            <SelectItem value="heavy">Heavy</SelectItem>
                            <SelectItem value="extra_heavy">Extra Heavy</SelectItem>
                          </SelectContent>
                        </Select>
                      </div>
                    </div>

                    <div className="space-y-2">
                      <Label className="text-blue-200">AI Engine</Label>
                      <div className="flex space-x-2">
                        <Button
                          variant={generator === "gemini" ? "default" : "outline"}
                          onClick={() => setGenerator("gemini")}
                          className={generator === "gemini" ? "bg-blue-600 hover:bg-blue-700" : "border-blue-500/30 text-blue-200 hover:bg-blue-600/20"}
                        >
                          Gemini
                        </Button>
                        <Button
                          variant={generator === "fal" ? "default" : "outline"}
                          onClick={() => setGenerator("fal")}
                          className={generator === "fal" ? "bg-blue-600 hover:bg-blue-700" : "border-blue-500/30 text-blue-200 hover:bg-blue-600/20"}
                        >
                          FAL.AI
                        </Button>
                      </div>
                    </div>

                    <div className="space-y-2">
                      <Label className="text-blue-200">Rendering Style</Label>
                      <Select value={selectedPreset} onValueChange={setSelectedPreset}>
                        <SelectTrigger className="bg-slate-800/50 border-blue-500/30 text-blue-100">
                          <SelectValue placeholder="Select rendering style">
                            {getCurrentPreset().name || "Octane Ultra Realistic"}
                          </SelectValue>
                        </SelectTrigger>
                        <SelectContent className="bg-slate-800 border-blue-500/30 max-h-64 overflow-y-auto">
                          <div className="p-2">
                            <Label className="text-xs text-blue-300 font-semibold">PHOTOREALISTIC</Label>
                            {getPresetsByCategory("photorealistic").map((preset) => (
                              <SelectItem key={preset.id} value={preset.name.toLowerCase().replace(/\s+/g, '_')}>
                                <div className="flex items-center justify-between w-full">
                                  <span>{preset.name}</span>
                                  <Badge className="ml-2 bg-orange-600/50 text-orange-100 text-xs">
                                    {preset.render_time_estimate}s
                                  </Badge>
                                </div>
                              </SelectItem>
                            ))}
                          </div>
                          <Separator className="bg-blue-500/30" />
                          <div className="p-2">
                            <Label className="text-xs text-blue-300 font-semibold">STYLIZED</Label>
                            {getPresetsByCategory("stylized").map((preset) => (
                              <SelectItem key={preset.id} value={preset.name.toLowerCase().replace(/\s+/g, '_')}>
                                <div className="flex items-center justify-between w-full">
                                  <span>{preset.name}</span>
                                  <Badge className="ml-2 bg-green-600/50 text-green-100 text-xs">
                                    {preset.render_time_estimate}s
                                  </Badge>
                                </div>
                              </SelectItem>
                            ))}
                          </div>
                          <Separator className="bg-blue-500/30" />
                          <div className="p-2">
                            <Label className="text-xs text-blue-300 font-semibold">CINEMATIC</Label>
                            {getPresetsByCategory("cinematic").map((preset) => (
                              <SelectItem key={preset.id} value={preset.name.toLowerCase().replace(/\s+/g, '_')}>
                                <div className="flex items-center justify-between w-full">
                                  <span>{preset.name}</span>
                                  <Badge className="ml-2 bg-purple-600/50 text-purple-100 text-xs">
                                    {preset.render_time_estimate}s
                                  </Badge>
                                </div>
                              </SelectItem>
                            ))}
                          </div>
                          <Separator className="bg-blue-500/30" />
                          <div className="p-2">
                            <Label className="text-xs text-blue-300 font-semibold">ANIME</Label>
                            {getPresetsByCategory("anime").map((preset) => (
                              <SelectItem key={preset.id} value={preset.name.toLowerCase().replace(/\s+/g, '_')}>
                                <div className="flex items-center justify-between w-full">
                                  <span>{preset.name}</span>
                                  <Badge className="ml-2 bg-pink-600/50 text-pink-100 text-xs">
                                    {preset.render_time_estimate}s
                                  </Badge>
                                </div>
                              </SelectItem>
                            ))}
                          </div>
                        </SelectContent>
                      </Select>
                      {getCurrentPreset().best_for_weight_gain && (
                        <div className="text-xs text-green-400 flex items-center">
                          <CheckCircle className="w-3 h-3 mr-1" />
                          Optimized for weight gain morphing
                        </div>
                      )}
                    </div>

                    <div className="space-y-2">
                      <div className="flex items-center justify-between">
                        <Label className="text-blue-200">Save to Gallery</Label>
                        <Switch
                          checked={saveToGallery}
                          onCheckedChange={setSaveToGallery}
                          className="data-[state=checked]:bg-blue-600"
                        />
                      </div>
                      <p className="text-xs text-blue-300/70">
                        Automatically save generated images to your gallery
                      </p>
                    </div>

                    <Button 
                      onClick={generateArtWithPreset}
                      disabled={loading || !prompt.trim()}
                      className="w-full bg-gradient-to-r from-blue-600 to-cyan-600 hover:from-blue-700 hover:to-cyan-700 text-white font-semibold py-3 shadow-lg shadow-blue-500/30"
                    >
                      {loading ? (
                        <>
                          <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                          Generating with {getCurrentPreset().name}...
                        </>
                      ) : (
                        <>
                          <Sparkles className="w-4 h-4 mr-2" />
                          Generate with {getCurrentPreset().name || "Professional Rendering"}
                        </>
                      )}
                    </Button>
                  </CardContent>
                </Card>

                {/* Generated Art Display */}
                <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl">
                  <CardHeader>
                    <CardTitle className="text-blue-100">Generated Artwork</CardTitle>
                  </CardHeader>
                  <CardContent>
                    {generatedArt ? (
                      <div className="space-y-4">
                        {renderImage(generatedArt)}
                        <div className="space-y-2">
                          <p className="text-blue-200 text-sm">{generatedArt.prompt}</p>
                          <div className="flex gap-2">
                            <Badge className="bg-blue-600/50 text-blue-100">{generatedArt.style}</Badge>
                            <Badge className="bg-cyan-600/50 text-cyan-100">{generatedArt.generator}</Badge>
                          </div>
                          
                          {/* Action buttons for generated art */}
                          <div className="flex flex-wrap gap-2 mt-4">
                            <Button
                              onClick={() => openFullView(generatedArt)}
                              size="sm"
                              className="bg-blue-600 hover:bg-blue-700 text-white"
                            >
                              <Eye className="w-4 h-4 mr-2" />
                              Full View
                            </Button>
                            <Button
                              onClick={() => saveImageToDevice(generatedArt)}
                              size="sm"
                              className="bg-green-600 hover:bg-green-700 text-white"
                            >
                              <Download className="w-4 h-4 mr-2" />
                              Save to Device
                            </Button>
                            <Button
                              onClick={() => {
                                // Add to gallery manually
                                const alreadyInGallery = gallery.some(galleryItem => 
                                  galleryItem.id === generatedArt.id || 
                                  (galleryItem.prompt === generatedArt.prompt && galleryItem.generator === generatedArt.generator)
                                );

                                if (alreadyInGallery) {
                                  toast({
                                    title: "Already in Gallery",
                                    description: "This image is already saved in your gallery",
                                  });
                                  return;
                                }

                                setGallery(prev => [generatedArt, ...prev]);
                                toast({
                                  title: "Added to Gallery",
                                  description: "Image successfully saved to your gallery",
                                });
                              }}
                              size="sm"
                              className="bg-emerald-600 hover:bg-emerald-700 text-white"
                            >
                              <Star className="w-4 h-4 mr-2" />
                              Add to Gallery
                            </Button>
                            <Button
                              onClick={() => uploadImageForTraining(generatedArt)}
                              size="sm"
                              className="bg-purple-600 hover:bg-purple-700 text-white"
                            >
                              <Upload className="w-4 h-4 mr-2" />
                              Upload for Training
                            </Button>
                            <Button
                              onClick={() => setSelectedArtForMorph(generatedArt)}
                              size="sm"
                              className="bg-orange-600 hover:bg-orange-700 text-white"
                            >
                              <TrendingUp className="w-4 h-4 mr-2" />
                              Create Weight Morph
                            </Button>
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="h-64 bg-gradient-to-br from-slate-800/50 to-slate-700/50 rounded-lg flex items-center justify-center border-2 border-dashed border-blue-500/30">
                        <div className="text-center">
                          <Sparkles className="w-12 h-12 text-blue-400/50 mx-auto mb-2" />
                          <p className="text-blue-300/70">Your generated art will appear here</p>
                        </div>
                      </div>
                    )}
                  </CardContent>
                </Card>
              </div>
            </TabsContent>

            <TabsContent value="presets" className="mt-8">
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
                {/* Preset Categories */}
                <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl">
                  <CardHeader className="pb-4">
                    <CardTitle className="flex items-center text-blue-100">
                      <Settings className="w-5 h-5 mr-2 text-cyan-400" />
                      Professional Rendering Presets
                    </CardTitle>
                    <CardDescription className="text-blue-200/70">
                      Industry-standard rendering styles optimized for fat fur weight gain animations
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-6">
                    {/* Category Tabs */}
                    <div className="grid grid-cols-2 gap-2">
                      {["photorealistic", "stylized", "cinematic", "anime"].map((category) => (
                        <Button
                          key={category}
                          variant={presetCategory === category ? "default" : "outline"}
                          onClick={() => setPresetCategory(category)}
                          className={`${presetCategory === category ? "bg-blue-600 hover:bg-blue-700" : "border-blue-500/30 text-blue-200 hover:bg-blue-600/20"} capitalize`}
                        >
                          {category}
                        </Button>
                      ))}
                    </div>

                    {/* Preset List */}
                    <div className="space-y-3 max-h-96 overflow-y-auto">
                      {getPresetsByCategory(presetCategory).map((preset) => (
                        <div 
                          key={preset.id}
                          onClick={() => setSelectedPreset(preset.name.toLowerCase().replace(/\s+/g, '_'))}
                          className={`cursor-pointer border-2 rounded-lg p-4 transition-all ${
                            selectedPreset === preset.name.toLowerCase().replace(/\s+/g, '_')
                              ? 'border-cyan-400 bg-cyan-500/20' 
                              : 'border-blue-500/30 hover:border-cyan-400/60'
                          }`}
                        >
                          <div className="flex items-center justify-between mb-2">
                            <h3 className="font-semibold text-blue-100">{preset.name}</h3>
                            <div className="flex gap-2">
                              <Badge className={`${
                                preset.quality_level === "ultra" ? "bg-purple-600/50 text-purple-100" :
                                preset.quality_level === "high" ? "bg-blue-600/50 text-blue-100" :
                                "bg-green-600/50 text-green-100"
                              } text-xs`}>
                                {preset.quality_level}
                              </Badge>
                              <Badge className="bg-orange-600/50 text-orange-100 text-xs">
                                {preset.render_time_estimate}s
                              </Badge>
                            </div>
                          </div>
                          <p className="text-blue-200/80 text-sm mb-2">{preset.render_engine} • {preset.style_category}</p>
                          {preset.best_for_weight_gain && (
                            <div className="flex items-center text-green-400 text-xs">
                              <Target className="w-3 h-3 mr-1" />
                              Weight Gain Optimized
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  </CardContent>
                </Card>

                {/* Preset Details */}
                <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl">
                  <CardHeader>
                    <CardTitle className="text-blue-100">
                      {getCurrentPreset().name || "Select a Preset"}
                    </CardTitle>
                    <CardDescription className="text-blue-200/70">
                      Detailed preset information and optimizations
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    {getCurrentPreset().name ? (
                      <div className="space-y-6">
                        {/* Preset Overview */}
                        <div className="bg-slate-800/50 rounded-lg p-4 space-y-3">
                          <div className="grid grid-cols-2 gap-4">
                            <div>
                              <Label className="text-blue-300 text-sm">Render Engine</Label>
                              <p className="text-blue-100 font-semibold">{getCurrentPreset().render_engine}</p>
                            </div>
                            <div>
                              <Label className="text-blue-300 text-sm">Quality Level</Label>
                              <p className="text-blue-100 font-semibold">{getCurrentPreset().quality_level}</p>
                            </div>
                            <div>
                              <Label className="text-blue-300 text-sm">Render Time</Label>
                              <p className="text-blue-100 font-semibold">{getCurrentPreset().render_time_estimate}s per frame</p>
                            </div>
                            <div>
                              <Label className="text-blue-300 text-sm">Category</Label>
                              <p className="text-blue-100 font-semibold capitalize">{getCurrentPreset().style_category}</p>
                            </div>
                          </div>
                        </div>

                        {/* Weight Gain Optimizations */}
                        {getCurrentPreset().weight_gain_optimizations && (
                          <div className="space-y-3">
                            <h3 className="text-blue-200 font-semibold flex items-center">
                              <TrendingUp className="w-4 h-4 mr-2" />
                              Weight Gain Optimizations
                            </h3>
                            <div className="bg-green-900/20 rounded-lg p-4 space-y-2">
                              {Object.entries(getCurrentPreset().weight_gain_optimizations || {}).map(([key, value]) => (
                                <div key={key} className="flex items-start space-x-2">
                                  <CheckCircle className="w-4 h-4 text-green-400 mt-0.5 flex-shrink-0" />
                                  <div>
                                    <span className="text-green-300 font-medium capitalize">{key.replace(/_/g, ' ')}: </span>
                                    <span className="text-green-100 text-sm">{value}</span>
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Animation Settings */}
                        {getCurrentPreset().animation_settings && (
                          <div className="space-y-3">
                            <h3 className="text-blue-200 font-semibold flex items-center">
                              <Video className="w-4 h-4 mr-2" />
                              Animation Features
                            </h3>
                            <div className="bg-purple-900/20 rounded-lg p-4 space-y-2">
                              {Object.entries(getCurrentPreset().animation_settings || {}).map(([key, value]) => (
                                <div key={key} className="flex items-center justify-between">
                                  <span className="text-purple-200 capitalize">{key.replace(/_/g, ' ')}</span>
                                  <Badge className={`${value ? 'bg-green-600/50 text-green-100' : 'bg-red-600/50 text-red-100'} text-xs`}>
                                    {value ? 'Enabled' : 'Disabled'}
                                  </Badge>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Quick Actions */}
                        <div className="flex gap-2">
                          <Button
                            onClick={() => setSelectedPreset(getCurrentPreset().name.toLowerCase().replace(/\s+/g, '_'))}
                            className="flex-1 bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-700 hover:to-blue-700"
                          >
                            <Target className="w-4 h-4 mr-2" />
                            Use This Preset
                          </Button>
                          <Button
                            variant="outline"
                            onClick={() => setShowPresetDetails(!showPresetDetails)}
                            className="border-blue-500/30 text-blue-200 hover:bg-blue-600/20"
                          >
                            <Eye className="w-4 h-4 mr-2" />
                            {showPresetDetails ? 'Hide' : 'Show'} Details
                          </Button>
                        </div>

                        {/* Extended Details */}
                        {showPresetDetails && (
                          <div className="space-y-4 border-t border-blue-500/30 pt-4">
                            <div>
                              <Label className="text-blue-300 font-semibold">Lighting Setup</Label>
                              <div className="bg-slate-800/50 rounded p-3 mt-2">
                                {Object.entries(getCurrentPreset().lighting_setup || {}).map(([key, value]) => (
                                  <div key={key} className="text-sm text-blue-200 mb-1">
                                    <span className="font-medium capitalize">{key.replace(/_/g, ' ')}: </span>
                                    <span className="text-blue-100">{value}</span>
                                  </div>
                                ))}
                              </div>
                            </div>
                            
                            <div>
                              <Label className="text-blue-300 font-semibold">Material Properties</Label>
                              <div className="bg-slate-800/50 rounded p-3 mt-2">
                                {Object.entries(getCurrentPreset().material_properties || {}).map(([key, value]) => (
                                  <div key={key} className="text-sm text-blue-200 mb-1">
                                    <span className="font-medium capitalize">{key.replace(/_/g, ' ')}: </span>
                                    <span className="text-blue-100">{typeof value === 'object' ? JSON.stringify(value) : value}</span>
                                  </div>
                                ))}
                              </div>
                            </div>
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="h-64 bg-gradient-to-br from-slate-800/50 to-slate-700/50 rounded-lg flex items-center justify-center border-2 border-dashed border-blue-500/30">
                        <div className="text-center">
                          <Settings className="w-12 h-12 text-blue-400/50 mx-auto mb-2" />
                          <p className="text-blue-300/70">Select a rendering preset to view details</p>
                        </div>
                      </div>
                    )}
                  </CardContent>
                </Card>
              </div>

              {/* Preset Comparison */}
              <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl mt-8">
                <CardHeader>
                  <CardTitle className="text-blue-100">Rendering Performance Comparison</CardTitle>
                  <CardDescription className="text-blue-200/70">
                    Compare render times and quality levels across different presets
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                    {renderingPresets.slice(0, 8).map((preset) => (
                      <div key={preset.id} className="bg-slate-800/50 rounded-lg p-4 space-y-2">
                        <h4 className="font-semibold text-blue-100 text-sm">{preset.name}</h4>
                        <div className="space-y-1">
                          <div className="flex justify-between text-xs">
                            <span className="text-blue-300">Speed</span>
                            <span className="text-blue-100">
                              {preset.render_time_estimate < 10 ? 'Very Fast' : 
                               preset.render_time_estimate < 30 ? 'Fast' :
                               preset.render_time_estimate < 50 ? 'Medium' : 'Slow'}
                            </span>
                          </div>
                          <Progress 
                            value={Math.max(10, 100 - (preset.render_time_estimate * 1.5))} 
                            className="h-2" 
                          />
                          <div className="flex justify-between text-xs">
                            <span className="text-blue-300">Quality</span>
                            <span className="text-blue-100 capitalize">{preset.quality_level}</span>
                          </div>
                          <Progress 
                            value={preset.quality_level === 'ultra' ? 100 : 
                                   preset.quality_level === 'high' ? 80 : 
                                   preset.quality_level === 'standard' ? 60 : 40} 
                            className="h-2" 
                          />
                        </div>
                        {preset.best_for_weight_gain && (
                          <Badge className="bg-green-600/50 text-green-100 text-xs w-full justify-center">
                            Weight Gain Optimized
                          </Badge>
                        )}
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>
            </TabsContent>

            <TabsContent value="morphing" className="mt-8">
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
                {/* Morphing Controls */}
                <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl">
                  <CardHeader className="pb-4">
                    <CardTitle className="flex items-center text-blue-100">
                      <TrendingUp className="w-5 h-5 mr-2 text-green-400" />
                      Weight Gain Morphing
                    </CardTitle>
                    <CardDescription className="text-blue-200/70">
                      Create progressive weight gain sequences from existing characters
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-6">
                    <div className="space-y-2">
                      <Label className="text-blue-200">Select Character to Morph</Label>
                      {gallery.length > 0 ? (
                        <div className="grid grid-cols-2 gap-2 max-h-64 overflow-y-auto">
                          {gallery.map((art) => (
                            <div 
                              key={art.id}
                              onClick={() => setSelectedArtForMorph(art)}
                              className={`cursor-pointer border-2 rounded-lg p-2 transition-all ${
                                selectedArtForMorph?.id === art.id 
                                  ? 'border-blue-400 bg-blue-500/20' 
                                  : 'border-blue-500/30 hover:border-blue-400/60'
                              }`}
                            >
                              <div className="aspect-square relative overflow-hidden rounded">
                                {renderImage(art)}
                              </div>
                              <p className="text-xs text-blue-200 mt-1 truncate">{art.prompt.slice(0, 30)}...</p>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <div className="text-center py-8 text-blue-300/70">
                          No characters available. Create some art first!
                        </div>
                      )}
                    </div>

                    {selectedArtForMorph && (
                      <>
                        <Separator className="bg-blue-500/30" />
                        
                        <div className="space-y-4">
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                            <div className="space-y-2">
                              <Label className="text-blue-200">Target Weight</Label>
                              <Select value={morphTargetWeight} onValueChange={setMorphTargetWeight}>
                                <SelectTrigger className="bg-slate-800/50 border-blue-500/30 text-blue-100">
                                  <SelectValue>
                                    {morphTargetWeight.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase())}
                                  </SelectValue>
                                </SelectTrigger>
                                <SelectContent className="bg-slate-800 border-blue-500/30 max-h-64 overflow-y-auto">
                                  {Object.entries(weightCategories).map(([key, info]) => (
                                    <SelectItem key={key} value={key}>
                                      <div className="flex items-center justify-between w-full">
                                        <span className="capitalize">{key.replace('_', ' ')}</span>
                                        <Badge className={`ml-2 text-xs ${
                                          info.belly_factor > 0.8 ? 'bg-red-600/50 text-red-100' :
                                          info.belly_factor > 0.5 ? 'bg-orange-600/50 text-orange-100' :
                                          info.belly_factor > 0.2 ? 'bg-yellow-600/50 text-yellow-100' :
                                          'bg-green-600/50 text-green-100'
                                        }`}>
                                          BMI {info.bmi_range?.[1] || 'N/A'}
                                        </Badge>
                                      </div>
                                    </SelectItem>
                                  ))}
                                </SelectContent>
                              </Select>
                              {getWeightCategoryInfo(morphTargetWeight).description && (
                                <p className="text-xs text-blue-300/70">
                                  {getWeightCategoryInfo(morphTargetWeight).description}
                                </p>
                              )}
                            </div>

                            <div className="space-y-2">
                              <Label className="text-blue-200">Body Type Distribution</Label>
                              <Select value={morphTargetBodyType} onValueChange={setMorphTargetBodyType}>
                                <SelectTrigger className="bg-slate-800/50 border-blue-500/30 text-blue-100">
                                  <SelectValue>
                                    {morphTargetBodyType.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase())}
                                  </SelectValue>
                                </SelectTrigger>
                                <SelectContent className="bg-slate-800 border-blue-500/30">
                                  {Object.entries(bodyTypes).map(([key, info]) => (
                                    <SelectItem key={key} value={key}>
                                      <div className="flex flex-col">
                                        <span className="capitalize font-medium">{key}</span>
                                        <span className="text-xs text-blue-300/70">{info.description}</span>
                                      </div>
                                    </SelectItem>
                                  ))}
                                </SelectContent>
                              </Select>
                              {getBodyTypeInfo(morphTargetBodyType).description && (
                                <p className="text-xs text-blue-300/70">
                                  {getBodyTypeInfo(morphTargetBodyType).description}
                                </p>
                              )}
                            </div>
                          </div>

                          <div className="space-y-2">
                            <Label className="text-blue-200">Morphing Steps: {morphSteps}</Label>
                            <Slider
                              value={[morphSteps]}
                              onValueChange={(value) => setMorphSteps(value[0])}
                              max={10}
                              min={3}
                              step={1}
                              className="w-full"
                            />
                            <div className="flex justify-between text-xs text-blue-300/70">
                              <span>Quick (3)</span>
                              <span>Detailed (10)</span>
                            </div>
                          </div>

                          <div className="space-y-2">
                            <Label className="text-blue-200">Progressive Intensity: {progressiveIntensity}x</Label>
                            <Slider
                              value={[progressiveIntensity]}
                              onValueChange={(value) => setProgressiveIntensity(value[0])}
                              max={2.0}
                              min={0.5}
                              step={0.1}
                              className="w-full"
                            />
                            <div className="flex justify-between text-xs text-blue-300/70">
                              <span>Gradual (0.5x)</span>
                              <span>Dramatic (2.0x)</span>
                            </div>
                          </div>

                          {/* Advanced Options */}
                          <div className="space-y-3 border-t border-blue-500/30 pt-4">
                            <h4 className="text-blue-200 font-medium">Smart Enhancement Options</h4>
                            
                            <div className="flex items-center justify-between">
                              <Label className="text-blue-200">Clothing-Aware Morphing</Label>
                              <Switch
                                checked={clothingAware}
                                onCheckedChange={setClothingAware}
                              />
                            </div>
                            <p className="text-xs text-blue-300/70">
                              Accounts for clothing stretch and fit during weight gain
                            </p>
                            
                            <div className="flex items-center justify-between">
                              <Label className="text-blue-200">Style Consistency</Label>
                              <Switch
                                checked={styleConsistency}
                                onCheckedChange={setStyleConsistency}
                              />
                            </div>
                            <p className="text-xs text-blue-300/70">
                              Maintains art style and character features throughout morphing
                            </p>
                          </div>

                          {/* Smart Analysis & Preview */}
                          <div className="space-y-2">
                            <div className="flex gap-2">
                              <Button
                                onClick={() => createSmartAnalysis(selectedArtForMorph.id)}
                                disabled={analyzingCharacter}
                                variant="outline"
                                className="flex-1 border-blue-500/30 text-blue-200 hover:bg-blue-600/20"
                              >
                                {analyzingCharacter ? (
                                  <>
                                    <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                                    Analyzing...
                                  </>
                                ) : (
                                  <>
                                    <Brain className="w-4 h-4 mr-2" />
                                    Smart Analysis
                                  </>
                                )}
                              </Button>
                              <Button
                                onClick={() => previewMorphBehavior(selectedArtForMorph.id)}
                                variant="outline"
                                className="flex-1 border-blue-500/30 text-blue-200 hover:bg-blue-600/20"
                              >
                                <Eye className="w-4 h-4 mr-2" />
                                Preview Morph
                              </Button>
                            </div>
                          </div>

                          {/* Smart Analysis Results */}
                          {smartAnalysis && (
                            <div className="bg-slate-800/50 rounded-lg p-4 space-y-3">
                              <h4 className="text-blue-200 font-medium flex items-center">
                                <Brain className="w-4 h-4 mr-2" />
                                Character Analysis
                              </h4>
                              <div className="grid grid-cols-2 gap-4 text-sm">
                                <div>
                                  <Label className="text-blue-300">Species</Label>
                                  <p className="text-blue-100 capitalize">{smartAnalysis.character_details.species}</p>
                                </div>
                                <div>
                                  <Label className="text-blue-300">Current Weight</Label>
                                  <p className="text-blue-100">{smartAnalysis.weight_distribution.overall_weight_level?.toFixed(1)}</p>
                                </div>
                                <div>
                                  <Label className="text-blue-300">Detected Clothing</Label>
                                  <p className="text-blue-100 text-xs">
                                    {smartAnalysis.clothing_analysis.detected_items?.join(', ') || 'None detected'}
                                  </p>
                                </div>
                                <div>
                                  <Label className="text-blue-300">Morph Compatibility</Label>
                                  <Progress 
                                    value={smartAnalysis.morph_compatibility.overall_score * 100} 
                                    className="h-2 mt-1" 
                                  />
                                </div>
                              </div>
                            </div>
                          )}

                          {/* Morph Preview */}
                          {morphPreview && (
                            <div className="bg-green-900/20 rounded-lg p-4 space-y-3">
                              <h4 className="text-green-200 font-medium flex items-center">
                                <Target className="w-4 h-4 mr-2" />
                                Morphing Preview
                              </h4>
                              <div className="space-y-2 text-sm">
                                <div>
                                  <Label className="text-green-300">Target: {morphPreview.target_information?.weight_category}</Label>
                                  <p className="text-green-100 text-xs">{morphPreview.target_information?.weight_description}</p>
                                </div>
                                <div>
                                  <Label className="text-green-300">Body Distribution: {morphPreview.target_information?.body_type}</Label>
                                  <p className="text-green-100 text-xs">{morphPreview.target_information?.body_type_description}</p>
                                </div>
                                {morphPreview.predicted_challenges?.length > 0 && (
                                  <div>
                                    <Label className="text-yellow-300">Potential Challenges</Label>
                                    <p className="text-yellow-100 text-xs">{morphPreview.predicted_challenges.join(', ')}</p>
                                  </div>
                                )}
                              </div>
                            </div>
                          )}
                        </div>

                        <Button 
                          onClick={createEnhancedMorphingSequence}
                          disabled={morphingLoading}
                          className="w-full bg-gradient-to-r from-green-600 to-blue-600 hover:from-green-700 hover:to-blue-700 text-white font-semibold py-3 shadow-lg shadow-green-500/30"
                        >
                          {morphingLoading ? (
                            <>
                              <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                              Creating Enhanced Sequence...
                            </>
                          ) : (
                            <>
                              <TrendingUp className="w-4 h-4 mr-2" />
                              Create Smart Weight Gain Sequence
                            </>
                          )}
                        </Button>
                      </>
                    )}
                  </CardContent>
                </Card>

                {/* Morphing Player */}
                <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl">
                  <CardHeader>
                    <CardTitle className="text-blue-100">Morphing Player</CardTitle>
                    <CardDescription className="text-blue-200/70">
                      Watch your character's weight gain transformation
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    {activeMorphing ? (
                      renderMorphingPlayer(activeMorphing)
                    ) : (
                      <div className="h-64 bg-gradient-to-br from-slate-800/50 to-slate-700/50 rounded-lg flex items-center justify-center border-2 border-dashed border-blue-500/30">
                        <div className="text-center">
                          <TrendingUp className="w-12 h-12 text-blue-400/50 mx-auto mb-2" />
                          <p className="text-blue-300/70">Create a morphing sequence to see animation</p>
                        </div>
                      </div>
                    )}
                  </CardContent>
                </Card>
              </div>

              {/* Morphing Sequences Gallery */}
              {morphingSequences.length > 0 && (
                <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl mt-8">
                  <CardHeader>
                    <CardTitle className="text-blue-100">Morphing Sequences</CardTitle>
                    <CardDescription className="text-blue-200/70">
                      All created weight gain sequences
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                      {morphingSequences.map((morphSeq) => (
                        <div key={morphSeq.id} className="space-y-3">
                          <div 
                            className="cursor-pointer hover:scale-105 transition-transform"
                            onClick={() => {
                              setActiveMorphing(morphSeq);
                              setCurrentMorphFrame(0);
                              setMorphPlaying(false);
                            }}
                          >
                            {morphSeq.sequence_images && morphSeq.sequence_images.length > 0 ? (
                              <img 
                                src={`data:image/png;base64,${morphSeq.sequence_images[0]}`}
                                alt="Morphing sequence"
                                className="w-full h-auto rounded-lg shadow-lg"
                              />
                            ) : (
                              <div className="w-full h-32 bg-gray-800 rounded-lg flex items-center justify-center">
                                <Loader2 className="w-6 h-6 animate-spin text-blue-400" />
                              </div>
                            )}
                          </div>
                          <div className="space-y-2">
                            <div className="flex gap-2">
                              <Badge className="bg-green-600/50 text-green-100 text-xs">
                                {morphSeq.target_weight}
                              </Badge>
                              <Badge className="bg-blue-600/50 text-blue-100 text-xs">
                                {morphSeq.sequence_images?.length || 0} frames
                              </Badge>
                            </div>
                            {morphSeq.status === "generating" && (
                              <Progress value={morphSeq.current_step / morphSeq.morph_steps * 100} className="w-full" />
                            )}
                          </div>
                        </div>
                      ))}
                    </div>
                  </CardContent>
                </Card>
              )}
            </TabsContent>

            <TabsContent value="video" className="mt-8">
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
                {/* Video Creation Controls */}
                <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl">
                  <CardHeader className="pb-4">
                    <CardTitle className="flex items-center text-blue-100">
                      <Video className="w-5 h-5 mr-2 text-purple-400" />
                      Weight Gain Video Maker
                    </CardTitle>
                    <CardDescription className="text-blue-200/70">
                      Create animated videos from your weight gain morphing sequences
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-6">
                    {/* Morphing Sequence Selection */}
                    <div className="space-y-2">
                      <Label className="text-blue-200">Select Morphing Sequence</Label>
                      {morphingSequences.length > 0 ? (
                        <div className="grid grid-cols-2 gap-2 max-h-64 overflow-y-auto">
                          {morphingSequences.map((morphSeq) => (
                            <div 
                              key={morphSeq.id}
                              onClick={() => setSelectedMorphForVideo(morphSeq)}
                              className={`cursor-pointer border-2 rounded-lg p-2 transition-all ${
                                selectedMorphForVideo?.id === morphSeq.id 
                                  ? 'border-purple-400 bg-purple-500/20' 
                                  : 'border-blue-500/30 hover:border-purple-400/60'
                              }`}
                            >
                              <div className="aspect-square relative overflow-hidden rounded">
                                {morphSeq.sequence_images && morphSeq.sequence_images.length > 0 ? (
                                  <img 
                                    src={`data:image/png;base64,${morphSeq.sequence_images[0]}`}
                                    alt="Morphing sequence"
                                    className="w-full h-full object-cover"
                                  />
                                ) : (
                                  <div className="w-full h-full bg-gray-800 flex items-center justify-center">
                                    <Loader2 className="w-6 h-6 animate-spin text-blue-400" />
                                  </div>
                                )}
                              </div>
                              <div className="mt-2 space-y-1">
                                <div className="flex gap-1">
                                  <Badge className="bg-green-600/50 text-green-100 text-xs">
                                    {morphSeq.target_weight}
                                  </Badge>
                                  <Badge className="bg-blue-600/50 text-blue-100 text-xs">
                                    {morphSeq.sequence_images?.length || 0}f
                                  </Badge>
                                </div>
                              </div>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <div className="text-center py-8 text-blue-300/70">
                          No morphing sequences available. Create some morphing sequences first!
                        </div>
                      )}
                    </div>

                    {selectedMorphForVideo && (
                      <>
                        <Separator className="bg-blue-500/30" />
                        
                        {/* Video Settings */}
                        <div className="space-y-4">
                          <h3 className="text-blue-200 font-semibold">Video Settings</h3>
                          
                          <div className="grid grid-cols-2 gap-4">
                            <div className="space-y-2">
                              <Label className="text-blue-200">Frame Rate: {videoSettings.fps} FPS</Label>
                              <Slider
                                value={[videoSettings.fps]}
                                onValueChange={(value) => setVideoSettings({...videoSettings, fps: value[0]})}
                                max={60}
                                min={12}
                                step={6}
                                className="w-full"
                              />
                            </div>
                            
                            <div className="space-y-2">
                              <Label className="text-blue-200">Duration: {videoSettings.duration}s</Label>
                              <Slider
                                value={[videoSettings.duration]}
                                onValueChange={(value) => setVideoSettings({...videoSettings, duration: value[0]})}
                                max={10}
                                min={1}
                                step={0.5}
                                className="w-full"
                              />
                            </div>
                          </div>

                          {/* Animation Effects */}
                          <div className="space-y-3">
                            <h4 className="text-blue-200 font-medium">Animation Effects</h4>
                            
                            <div className="flex items-center justify-between">
                              <Label className="text-blue-200">Loop Video</Label>
                              <Switch
                                checked={videoSettings.loop}
                                onCheckedChange={(checked) => setVideoSettings({...videoSettings, loop: checked})}
                              />
                            </div>
                            
                            <div className="flex items-center justify-between">
                              <Label className="text-blue-200">Smooth Transitions</Label>
                              <Switch
                                checked={videoSettings.smooth_transitions}
                                onCheckedChange={(checked) => setVideoSettings({...videoSettings, smooth_transitions: checked})}
                              />
                            </div>
                            
                            <div className="flex items-center justify-between">
                              <Label className="text-blue-200">Breathing Effect</Label>
                              <Switch
                                checked={videoSettings.breathing_effect}
                                onCheckedChange={(checked) => setVideoSettings({...videoSettings, breathing_effect: checked})}
                              />
                            </div>
                            
                            <div className="flex items-center justify-between">
                              <Label className="text-blue-200">Jiggle Physics</Label>
                              <Switch
                                checked={videoSettings.jiggle_physics}
                                onCheckedChange={(checked) => setVideoSettings({...videoSettings, jiggle_physics: checked})}
                              />
                            </div>
                          </div>
                        </div>

                        {/* Character Analysis Button */}
                        <Button
                          onClick={() => analyzeCharacter(selectedMorphForVideo.base_art_id)}
                          disabled={analyzingCharacter}
                          variant="outline"
                          className="w-full border-blue-500/30 text-blue-200 hover:bg-blue-600/20"
                        >
                          {analyzingCharacter ? (
                            <>
                              <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                              Analyzing Character...
                            </>
                          ) : (
                            <>
                              <Eye className="w-4 h-4 mr-2" />
                              Analyze Character
                            </>
                          )}
                        </Button>

                        {/* Generate Video Button */}
                        <Button 
                          onClick={createWeightGainVideo}
                          disabled={videoLoading}
                          className="w-full bg-gradient-to-r from-purple-600 to-blue-600 hover:from-purple-700 hover:to-blue-700 text-white font-semibold py-3 shadow-lg shadow-purple-500/30"
                        >
                          {videoLoading ? (
                            <>
                              <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                              Creating Video...
                            </>
                          ) : (
                            <>
                              <Camera className="w-4 h-4 mr-2" />
                              Generate Weight Gain Video
                            </>
                          )}
                        </Button>
                      </>
                    )}
                  </CardContent>
                </Card>

                {/* Video Player & Character Analysis */}
                <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl">
                  <CardHeader>
                    <CardTitle className="text-blue-100">Video Player & Analysis</CardTitle>
                    <CardDescription className="text-blue-200/70">
                      Preview generated videos and character analysis
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-6">
                    {/* Character Analysis Display */}
                    {characterAnalysis && (
                      <div className="space-y-4">
                        <h3 className="text-blue-200 font-semibold">Character Analysis</h3>
                        <div className="bg-slate-800/50 rounded-lg p-4 space-y-3">
                          <div className="grid grid-cols-2 gap-4 text-sm">
                            <div>
                              <Label className="text-blue-300">Species</Label>
                              <p className="text-blue-100">{characterAnalysis.character_features.estimated_species}</p>
                            </div>
                            <div>
                              <Label className="text-blue-300">Weight Level</Label>
                              <p className="text-blue-100">{characterAnalysis.weight_analysis.current_weight_level?.toFixed(1)}</p>
                            </div>
                            <div>
                              <Label className="text-blue-300">Belly Size</Label>
                              <Progress value={characterAnalysis.body_composition.belly_size * 100} className="mt-1" />
                            </div>
                            <div>
                              <Label className="text-blue-300">Jiggle Potential</Label>
                              <Progress value={characterAnalysis.animation_potential.jiggle_potential * 100} className="mt-1" />
                            </div>
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Video Player */}
                    {activeVideo ? (
                      <div className="space-y-4">
                        <h3 className="text-blue-200 font-semibold">Generated Video</h3>
                        {renderVideoPlayer(activeVideo)}
                        <div className="space-y-2">
                          <div className="flex gap-2">
                            <Badge className="bg-purple-600/50 text-purple-100">{activeVideo.animation_type}</Badge>
                            <Badge className="bg-blue-600/50 text-blue-100">{activeVideo.frame_count || videoFrames.length} frames</Badge>
                            <Badge className="bg-green-600/50 text-green-100">{videoDuration?.toFixed(1) || '0'}s</Badge>
                          </div>
                          <Button
                            variant="outline"
                            className="w-full border-blue-500/30 text-blue-200 hover:bg-blue-600/20"
                            onClick={() => {
                              // Create download for frame sequence
                              if (videoFrames.length > 0) {
                                const link = document.createElement('a');
                                const videoInfo = {
                                  frames: videoFrames,
                                  fps: videoFps,
                                  duration: videoDuration,
                                  format: 'frame_sequence'
                                };
                                const blob = new Blob([JSON.stringify(videoInfo)], { type: 'application/json' });
                                link.href = URL.createObjectURL(blob);
                                link.download = `weight_gain_animation_${activeVideo.id}.json`;
                                document.body.appendChild(link);
                                link.click();
                                document.body.removeChild(link);
                              }
                            }}
                          >
                            <Download className="w-4 h-4 mr-2" />
                            Download Animation Data
                          </Button>
                        </div>
                      </div>
                    ) : (
                      <div className="h-64 bg-gradient-to-br from-slate-800/50 to-slate-700/50 rounded-lg flex items-center justify-center border-2 border-dashed border-blue-500/30">
                        <div className="text-center">
                          <Video className="w-12 h-12 text-blue-400/50 mx-auto mb-2" />
                          <p className="text-blue-300/70">Generated videos will appear here</p>
                        </div>
                      </div>
                    )}
                  </CardContent>
                </Card>
              </div>

              {/* Generated Videos Gallery */}
              {generatedVideos.length > 0 && (
                <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl mt-8">
                  <CardHeader>
                    <CardTitle className="text-blue-100">Video Gallery</CardTitle>
                    <CardDescription className="text-blue-200/70">
                      All your generated weight gain videos
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                      {generatedVideos.map((video) => (
                        <div key={video.id} className="space-y-3">
                          <div 
                            className="cursor-pointer hover:scale-105 transition-transform"
                            onClick={() => setActiveVideo(video)}
                          >
                            {video.video_data ? (
                              <video
                                className="w-full h-auto rounded-lg shadow-lg"
                                muted
                                loop
                                onMouseEnter={(e) => e.target.play()}
                                onMouseLeave={(e) => e.target.pause()}
                              >
                                <source
                                  src={`data:video/mp4;base64,${video.video_data}`}
                                  type="video/mp4"
                                />
                              </video>
                            ) : (
                              <div className="w-full h-32 bg-gray-800 rounded-lg flex items-center justify-center">
                                {video.status === "generating" ? (
                                  <Loader2 className="w-6 h-6 animate-spin text-purple-400" />
                                ) : (
                                  <Video className="w-6 h-6 text-purple-400" />
                                )}
                              </div>
                            )}
                          </div>
                          <div className="space-y-2">
                            <div className="flex gap-2">
                              <Badge className="bg-purple-600/50 text-purple-100 text-xs">
                                {video.animation_type}
                              </Badge>
                              <Badge className="bg-blue-600/50 text-blue-100 text-xs">
                                {video.frame_count}f
                              </Badge>
                              <Badge className="bg-green-600/50 text-green-100 text-xs">
                                {video.duration?.toFixed(1)}s
                              </Badge>
                            </div>
                            {video.status === "generating" && (
                              <Progress value={50} className="w-full" />
                            )}
                          </div>
                        </div>
                      ))}
                    </div>
                  </CardContent>
                </Card>
              )}
            </TabsContent>

            <TabsContent value="training" className="mt-8">
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
                {/* Training Upload */}
                <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl">
                  <CardHeader className="pb-4">
                    <CardTitle className="flex items-center text-blue-100">
                      <Brain className="w-5 h-5 mr-2 text-purple-400" />
                      AI Training Upload
                    </CardTitle>
                    <CardDescription className="text-blue-200/70">
                      Upload images and videos to improve AI weight gain understanding and morphing accuracy
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-6">
                    {/* File Upload */}
                    <div className="space-y-2">
                      <Label className="text-blue-200">Training Content</Label>
                      <Input
                        type="file"
                        accept="image/*,video/*"
                        onChange={(e) => setTrainingFile(e.target.files[0])}
                        className="bg-slate-800/50 border-blue-500/30 text-blue-100 file:bg-blue-600 file:text-white file:border-0 file:rounded file:px-4 file:py-2 file:mr-4"
                      />
                      {trainingFile && (
                        <p className="text-blue-300 text-sm">
                          Selected: {trainingFile.name} ({(trainingFile.size / 1024 / 1024).toFixed(2)} MB)
                        </p>
                      )}
                    </div>

                    {/* Training Labels */}
                    <div className="space-y-2">
                      <Label className="text-blue-200">Training Labels</Label>
                      <div className="flex flex-wrap gap-2">
                        {['weight_gain', 'morphing', 'character_consistency', 'video_physics', 'fat_distribution', 'breathing', 'jiggle'].map((label) => (
                          <Button
                            key={label}
                            variant={trainingLabels.includes(label) ? "default" : "outline"}
                            size="sm"
                            onClick={() => toggleTrainingLabel(label)}
                            className={trainingLabels.includes(label) 
                              ? "bg-purple-600 hover:bg-purple-700" 
                              : "border-blue-500/30 text-blue-200 hover:bg-purple-600/20"}
                          >
                            {label.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase())}
                          </Button>
                        ))}
                      </div>
                    </div>

                    {/* Annotations */}
                    <div className="space-y-2">
                      <Label className="text-blue-200">Annotations & Description</Label>
                      <textarea
                        value={trainingAnnotations}
                        onChange={(e) => setTrainingAnnotations(e.target.value)}
                        placeholder="Describe the weight gain progression, character features, or animation techniques..."
                        className="w-full h-24 bg-slate-800/50 border border-blue-500/30 text-blue-100 placeholder:text-blue-300/50 rounded px-3 py-2 focus:border-blue-400 resize-none"
                      />
                    </div>

                    {/* Upload Button */}
                    <Button 
                      onClick={uploadTrainingContent}
                      disabled={uploadingTraining || !trainingFile}
                      className="w-full bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-700 hover:to-indigo-700 text-white font-semibold py-3 shadow-lg shadow-purple-500/30"
                    >
                      {uploadingTraining ? (
                        <>
                          <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                          Processing Training Data...
                        </>
                      ) : (
                        <>
                          <Upload className="w-4 h-4 mr-2" />
                          Upload for AI Training
                        </>
                      )}
                    </Button>

                    {/* Enhanced Generation */}
                    <div className="border-t border-blue-500/30 pt-4">
                      <Button 
                        onClick={generateWithTrainingEnhancement}
                        disabled={loading}
                        className="w-full bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-700 hover:to-teal-700 text-white font-semibold py-3 shadow-lg shadow-emerald-500/30"
                      >
                        {loading ? (
                          <>
                            <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                            Generating with AI Training...
                          </>
                        ) : (
                          <>
                            <Brain className="w-4 h-4 mr-2" />
                            Generate with Training Enhancement
                          </>
                        )}
                      </Button>
                    </div>
                  </CardContent>
                </Card>

                {/* Training Insights */}
                <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl">
                  <CardHeader>
                    <CardTitle className="flex items-center text-blue-100">
                      <BarChart3 className="w-5 h-5 mr-2 text-green-400" />
                      Training Insights
                    </CardTitle>
                    <CardDescription className="text-blue-200/70">
                      AI learning progress and performance metrics
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    {trainingInsights ? (
                      <div className="space-y-6">
                        {/* Learning Progress */}
                        <div className="space-y-4">
                          <h3 className="text-blue-200 font-semibold flex items-center">
                            <Activity className="w-4 h-4 mr-2" />
                            Learning Progress
                          </h3>
                          <div className="space-y-3">
                            {Object.entries(trainingInsights.learning_progress || {}).map(([key, value]) => (
                              <div key={key} className="space-y-1">
                                <div className="flex justify-between text-sm">
                                  <span className="text-blue-200 capitalize">{key.replace('_', ' ')}</span>
                                  <span className="text-blue-100">{(value * 100).toFixed(1)}%</span>
                                </div>
                                <Progress value={value * 100} className="h-2" />
                              </div>
                            ))}
                          </div>
                        </div>

                        {/* Training Statistics */}
                        <div className="bg-slate-800/50 rounded-lg p-4 space-y-3">
                          <h3 className="text-blue-200 font-semibold flex items-center">
                            <Database className="w-4 h-4 mr-2" />
                            Training Statistics
                          </h3>
                          <div className="grid grid-cols-2 gap-4">
                            <div className="text-center">
                              <div className="text-2xl font-bold text-blue-100">
                                {trainingInsights.total_training_samples || 0}
                              </div>
                              <div className="text-sm text-blue-300">Training Samples</div>
                            </div>
                            <div className="text-center">
                              <div className="text-2xl font-bold text-green-400">
                                {((trainingInsights.model_accuracy || 0) * 100).toFixed(1)}%
                              </div>
                              <div className="text-sm text-blue-300">Model Accuracy</div>
                            </div>
                          </div>
                        </div>

                        {/* Recent Improvements */}
                        {trainingInsights.recent_improvements && (
                          <div className="space-y-3">
                            <h3 className="text-blue-200 font-semibold">Recent Improvements</h3>
                            <div className="space-y-2">
                              {Object.entries(trainingInsights.recent_improvements).map(([key, value]) => (
                                <div key={key} className="flex items-center justify-between bg-green-900/20 rounded p-2">
                                  <span className="text-green-300 capitalize text-sm">{key.replace('_', ' ')}</span>
                                  <Badge className="bg-green-600/50 text-green-100">
                                    +{(value * 100).toFixed(1)}%
                                  </Badge>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Recommendations */}
                        {trainingInsights.training_recommendations && (
                          <div className="space-y-3">
                            <h3 className="text-blue-200 font-semibold">Training Recommendations</h3>
                            <div className="space-y-2">
                              {trainingInsights.training_recommendations.map((rec, index) => (
                                <div key={index} className="flex items-start space-x-2">
                                  <CheckCircle className="w-4 h-4 text-yellow-400 mt-0.5 flex-shrink-0" />
                                  <span className="text-blue-200 text-sm">{rec}</span>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="h-64 bg-gradient-to-br from-slate-800/50 to-slate-700/50 rounded-lg flex items-center justify-center border-2 border-dashed border-blue-500/30">
                        <div className="text-center">
                          <Brain className="w-12 h-12 text-blue-400/50 mx-auto mb-2" />
                          <p className="text-blue-300/70">Loading training insights...</p>
                        </div>
                      </div>
                    )}
                  </CardContent>
                </Card>
              </div>
            </TabsContent>

            <TabsContent value="gallery" className="mt-8">
              <Card className="bg-black/40 backdrop-blur-lg border border-blue-500/30 shadow-2xl">
                <CardHeader>
                  <CardTitle className="text-blue-100">Art Gallery</CardTitle>
                  <CardDescription className="text-blue-200/70">
                    Recent creations from the community
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  {gallery.length > 0 ? (
                    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                      {gallery.map((art, index) => (
                        <div key={art.id || index} className="space-y-3">
                          {renderImage(art)}
                          <div className="space-y-2">
                            <p className="text-blue-200 text-sm line-clamp-2">{art.prompt}</p>
                            <div className="flex gap-2">
                              <Badge className="bg-blue-600/50 text-blue-100 text-xs">{art.style}</Badge>
                              <Badge className="bg-cyan-600/50 text-cyan-100 text-xs">{art.generator}</Badge>
                              {art.morphing_sequences && art.morphing_sequences.length > 0 && (
                                <Badge className="bg-green-600/50 text-green-100 text-xs">
                                  {art.morphing_sequences.length} morphs
                                </Badge>
                              )}
                            </div>
                            
                            {/* Gallery item actions */}
                            <div className="flex flex-wrap gap-1">
                              <Button
                                onClick={() => openFullView(art)}
                                size="sm"
                                variant="outline"
                                className="border-blue-500/30 text-blue-200 hover:bg-blue-600/20 text-xs px-2 py-1 h-7"
                              >
                                <Eye className="w-3 h-3 mr-1" />
                                View
                              </Button>
                              <Button
                                onClick={() => saveImageToDevice(art)}
                                size="sm"
                                variant="outline"
                                className="border-green-500/30 text-green-200 hover:bg-green-600/20 text-xs px-2 py-1 h-7"
                              >
                                <Download className="w-3 h-3 mr-1" />
                                Save
                              </Button>
                              <Button
                                onClick={() => uploadImageForTraining(art)}
                                size="sm"
                                variant="outline"
                                className="border-purple-500/30 text-purple-200 hover:bg-purple-600/20 text-xs px-2 py-1 h-7"
                              >
                                <Upload className="w-3 h-3 mr-1" />
                                Train
                              </Button>
                              <Button
                                onClick={() => setSelectedArtForMorph(art)}
                                size="sm"
                                variant="outline"
                                className="border-orange-500/30 text-orange-200 hover:bg-orange-600/20 text-xs px-2 py-1 h-7"
                              >
                                <TrendingUp className="w-3 h-3 mr-1" />
                                Morph
                              </Button>
                              <Button
                                onClick={() => {
                                  setGallery(prev => prev.filter((_, i) => i !== index));
                                  toast({
                                    title: "Removed from Gallery",
                                    description: "Image removed from your gallery",
                                  });
                                }}
                                size="sm"
                                variant="outline"
                                className="border-red-500/30 text-red-200 hover:bg-red-600/20 text-xs px-2 py-1 h-7"
                              >
                                <Trash2 className="w-3 h-3 mr-1" />
                                Delete
                              </Button>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="text-center py-12">
                      <Palette className="w-16 h-16 text-blue-400/50 mx-auto mb-4" />
                      <p className="text-blue-300/70">No artworks in gallery yet. Create your first piece!</p>
                    </div>
                  )}
                </CardContent>
              </Card>
            </TabsContent>
          </Tabs>
        </div>
      </div>

      {/* Mature Content Unlock Modal */}
      <Dialog open={showUnlockModal} onOpenChange={setShowUnlockModal}>
        <DialogContent className="bg-slate-900 border border-orange-500/30">
          <DialogHeader>
            <DialogTitle className="text-orange-100">Content Access Verification</DialogTitle>
            <DialogDescription className="text-orange-200/70">
              Enter the access code to enable mature content features. This application contains adult-oriented content.
            </DialogDescription>
          </DialogHeader>
          <div className="space-y-4 py-4">
            <div className="space-y-2">
              <Label className="text-orange-200">Access Code</Label>
              <Input
                type="password"
                value={unlockCode}
                onChange={(e) => setUnlockCode(e.target.value)}
                onKeyPress={(e) => e.key === 'Enter' && handleUnlockCode()}
                placeholder="Enter access code"
                className="bg-slate-800/50 border-orange-500/30 text-orange-100 placeholder:text-orange-300/50 focus:border-orange-400"
              />
            </div>
            {unlockAttempts > 0 && (
              <Alert className="border-red-500/30 bg-red-900/20">
                <AlertDescription className="text-red-200">
                  Incorrect code. Attempts: {unlockAttempts}/3
                </AlertDescription>
              </Alert>
            )}
          </div>
          <DialogFooter>
            <Button 
              variant="outline" 
              onClick={() => {
                setShowUnlockModal(false);
                setUnlockCode('');
                setUnlockAttempts(0);
              }}
              className="border-slate-500/30 text-slate-200 hover:bg-slate-600/20"
            >
              Cancel
            </Button>
            <Button 
              onClick={handleUnlockCode}
              className="bg-orange-600 hover:bg-orange-700 text-white"
            >
              Verify Access
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Full View Image Modal */}
      <Dialog open={showFullView} onOpenChange={setShowFullView}>
        <DialogContent className="max-w-screen-lg w-full h-full md:max-w-4xl md:h-auto bg-black/95 border-none p-0 overflow-hidden">
          <div className="relative w-full h-full flex items-center justify-center">
            {fullViewImage && (
              <>
                {/* Close button */}
                <Button
                  variant="outline"
                  size="sm"
                  onClick={closeFullView}
                  className="absolute top-4 right-4 z-10 bg-black/50 border-white/30 text-white hover:bg-black/70"
                >
                  ✕
                </Button>
                
                {/* Image */}
                <div className="w-full h-full flex items-center justify-center p-4">
                  <img
                    src={fullViewImage.image_data 
                      ? `data:image/png;base64,${fullViewImage.image_data}`
                      : fullViewImage.image_url}
                    alt={fullViewImage.prompt || "Generated art"}
                    className="max-w-full max-h-full object-contain rounded-lg"
                    style={{
                      maxHeight: 'calc(100vh - 8rem)',
                      maxWidth: 'calc(100vw - 2rem)'
                    }}
                  />
                </div>
                
                {/* Action buttons bar */}
                <div className="absolute bottom-4 left-1/2 transform -translate-x-1/2 bg-black/70 backdrop-blur-sm rounded-full px-6 py-3 flex space-x-4">
                  <Button
                    size="sm"
                    onClick={() => saveImageToDevice(fullViewImage)}
                    className="bg-green-600 hover:bg-green-700 text-white rounded-full"
                  >
                    <Download className="w-4 h-4 mr-2" />
                    Save
                  </Button>
                  <Button
                    size="sm"
                    onClick={() => {
                      uploadImageForTraining(fullViewImage);
                      closeFullView();
                    }}
                    className="bg-purple-600 hover:bg-purple-700 text-white rounded-full"
                  >
                    <Upload className="w-4 h-4 mr-2" />
                    Train
                  </Button>
                  <Button
                    size="sm"
                    onClick={() => {
                      navigator.share && navigator.share({
                        title: 'FurGen Studio Art',
                        text: fullViewImage.prompt,
                        url: window.location.href
                      }).catch(() => {
                        // Fallback to clipboard
                        navigator.clipboard.writeText(window.location.href);
                        toast({
                          title: "Link Copied",
                          description: "Art link copied to clipboard",
                        });
                      });
                    }}
                    className="bg-blue-600 hover:bg-blue-700 text-white rounded-full"
                  >
                    <Camera className="w-4 h-4 mr-2" />
                    Share
                  </Button>
                </div>
                
                {/* Image info */}
                <div className="absolute top-4 left-4 bg-black/70 backdrop-blur-sm rounded-lg px-4 py-2 max-w-md">
                  <p className="text-white text-sm font-medium mb-1">
                    {fullViewImage.style} • {fullViewImage.generator}
                  </p>
                  <p className="text-gray-300 text-xs line-clamp-2">
                    {fullViewImage.prompt}
                  </p>
                </div>
              </>
            )}
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}

export default App;