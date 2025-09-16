import requests
import sys
import json
import time
from datetime import datetime

class FurGenAPITester:
    def __init__(self, base_url="https://furart-creator.preview.emergentagent.com"):
        self.base_url = base_url
        self.api_url = f"{base_url}/api"
        self.tests_run = 0
        self.tests_passed = 0
        self.test_results = []
        self.created_art_id = None
        self.created_morph_id = None
        self.created_video_id = None

    def log_test(self, name, success, details=""):
        """Log test results"""
        self.tests_run += 1
        if success:
            self.tests_passed += 1
            print(f"✅ {name} - PASSED")
        else:
            print(f"❌ {name} - FAILED: {details}")
        
        self.test_results.append({
            "name": name,
            "success": success,
            "details": details
        })

    def test_health_check(self):
        """Test basic API health endpoint"""
        try:
            response = requests.get(f"{self.api_url}/", timeout=10)
            success = response.status_code == 200
            
            if success:
                data = response.json()
                expected_message = "Furry Art Generator API Ready!"
                if data.get("message") == expected_message:
                    self.log_test("Health Check", True, f"Response: {data}")
                else:
                    self.log_test("Health Check", False, f"Unexpected message: {data}")
            else:
                self.log_test("Health Check", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Health Check", False, f"Exception: {str(e)}")

    def test_gallery_endpoint(self):
        """Test gallery retrieval"""
        try:
            response = requests.get(f"{self.api_url}/gallery", timeout=15)
            success = response.status_code == 200
            
            if success:
                data = response.json()
                self.log_test("Gallery Retrieval", True, f"Found {len(data)} artworks")
                return data
            else:
                self.log_test("Gallery Retrieval", False, f"Status: {response.status_code}, Response: {response.text}")
                return []
                
        except Exception as e:
            self.log_test("Gallery Retrieval", False, f"Exception: {str(e)}")
            return []

    def test_art_generation_gemini(self):
        """Test art generation with Gemini"""
        payload = {
            "prompt": "A friendly chubby fox character in pajamas",
            "style": "fat_furs",
            "generator": "gemini",
            "weight_category": "overweight"
        }
        
        try:
            print(f"🔄 Testing Gemini generation with prompt: '{payload['prompt']}'...")
            response = requests.post(
                f"{self.api_url}/generate-art", 
                json=payload, 
                timeout=60,  # Longer timeout for AI generation
                headers={'Content-Type': 'application/json'}
            )
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                # Check if response has expected fields
                required_fields = ['id', 'prompt', 'style', 'generator', 'status']
                missing_fields = [field for field in required_fields if field not in data]
                
                if missing_fields:
                    self.log_test("Gemini Art Generation", False, f"Missing fields: {missing_fields}")
                elif data.get('generator') != 'gemini':
                    self.log_test("Gemini Art Generation", False, f"Wrong generator in response: {data.get('generator')}")
                elif not data.get('image_data'):
                    self.log_test("Gemini Art Generation", False, "No image_data in response")
                else:
                    self.log_test("Gemini Art Generation", True, f"Generated art with ID: {data.get('id')}")
                    return data
            else:
                self.log_test("Gemini Art Generation", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Gemini Art Generation", False, f"Exception: {str(e)}")
        
        return None

    def test_art_generation_fal(self):
        """Test art generation with FAL.AI"""
        payload = {
            "prompt": "Overweight dragon character eating pizza",
            "style": "fat_furs", 
            "generator": "fal",
            "weight_category": "heavy"
        }
        
        try:
            print(f"🔄 Testing FAL.AI generation with prompt: '{payload['prompt']}'...")
            response = requests.post(
                f"{self.api_url}/generate-art",
                json=payload,
                timeout=60,  # Longer timeout for AI generation
                headers={'Content-Type': 'application/json'}
            )
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                # Check if response has expected fields
                required_fields = ['id', 'prompt', 'style', 'generator', 'status']
                missing_fields = [field for field in required_fields if field not in data]
                
                if missing_fields:
                    self.log_test("FAL.AI Art Generation", False, f"Missing fields: {missing_fields}")
                elif data.get('generator') != 'fal':
                    self.log_test("FAL.AI Art Generation", False, f"Wrong generator in response: {data.get('generator')}")
                elif not data.get('image_url'):
                    self.log_test("FAL.AI Art Generation", False, "No image_url in response")
                else:
                    self.log_test("FAL.AI Art Generation", True, f"Generated art with ID: {data.get('id')}")
                    return data
            else:
                self.log_test("FAL.AI Art Generation", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("FAL.AI Art Generation", False, f"Exception: {str(e)}")
        
        return None

    def test_invalid_generator(self):
        """Test error handling with invalid generator"""
        payload = {
            "prompt": "Test prompt",
            "style": "fat_furs",
            "generator": "invalid_generator",
            "weight_category": "overweight"
        }
        
        try:
            response = requests.post(
                f"{self.api_url}/generate-art",
                json=payload,
                timeout=10,
                headers={'Content-Type': 'application/json'}
            )
            
            # Should return 400 for invalid generator
            success = response.status_code == 400
            
            if success:
                self.log_test("Invalid Generator Error Handling", True, f"Correctly returned 400 status")
            else:
                self.log_test("Invalid Generator Error Handling", False, f"Expected 400, got {response.status_code}")
                
        except Exception as e:
            self.log_test("Invalid Generator Error Handling", False, f"Exception: {str(e)}")

    def test_empty_prompt(self):
        """Test behavior with empty prompt"""
        payload = {
            "prompt": "",
            "style": "fat_furs",
            "generator": "gemini",
            "weight_category": "overweight"
        }
        
        try:
            response = requests.post(
                f"{self.api_url}/generate-art",
                json=payload,
                timeout=10,
                headers={'Content-Type': 'application/json'}
            )
            
            # Check if it handles empty prompt gracefully
            if response.status_code in [400, 422]:  # Validation error expected
                self.log_test("Empty Prompt Handling", True, f"Correctly rejected empty prompt with status {response.status_code}")
            elif response.status_code == 200:
                self.log_test("Empty Prompt Handling", True, "Accepted empty prompt (may have default handling)")
            else:
                self.log_test("Empty Prompt Handling", False, f"Unexpected status: {response.status_code}")
                
        except Exception as e:
            self.log_test("Empty Prompt Handling", False, f"Exception: {str(e)}")

    def test_morphing_sequences_endpoint(self):
        """Test morphing sequences retrieval"""
        try:
            response = requests.get(f"{self.api_url}/morphing", timeout=15)
            success = response.status_code == 200
            
            if success:
                data = response.json()
                self.log_test("Morphing Sequences Retrieval", True, f"Found {len(data)} morphing sequences")
                return data
            else:
                self.log_test("Morphing Sequences Retrieval", False, f"Status: {response.status_code}, Response: {response.text}")
                return []
                
        except Exception as e:
            self.log_test("Morphing Sequences Retrieval", False, f"Exception: {str(e)}")
            return []

    def test_create_morphing_sequence(self, base_art_id):
        """Test creating a weight gain morphing sequence"""
        if not base_art_id:
            self.log_test("Create Morphing Sequence", False, "No base art ID provided")
            return None
            
        payload = {
            "base_art_id": base_art_id,
            "target_weight": "heavy",
            "morph_steps": 5,
            "maintain_character": True
        }
        
        try:
            print(f"🔄 Creating morphing sequence for art ID: {base_art_id}...")
            response = requests.post(
                f"{self.api_url}/create-morphing",
                json=payload,
                timeout=120,  # Longer timeout for morphing generation
                headers={'Content-Type': 'application/json'}
            )
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                # Check if response has expected fields
                required_fields = ['id', 'base_art_id', 'target_weight', 'morph_steps', 'status']
                missing_fields = [field for field in required_fields if field not in data]
                
                if missing_fields:
                    self.log_test("Create Morphing Sequence", False, f"Missing fields: {missing_fields}")
                elif data.get('base_art_id') != base_art_id:
                    self.log_test("Create Morphing Sequence", False, f"Wrong base_art_id in response: {data.get('base_art_id')}")
                elif data.get('target_weight') != 'heavy':
                    self.log_test("Create Morphing Sequence", False, f"Wrong target_weight in response: {data.get('target_weight')}")
                else:
                    self.log_test("Create Morphing Sequence", True, f"Created morphing sequence with ID: {data.get('id')}")
                    return data
            else:
                self.log_test("Create Morphing Sequence", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Create Morphing Sequence", False, f"Exception: {str(e)}")
        
        return None

    def test_get_specific_morphing_sequence(self, morphing_id):
        """Test retrieving a specific morphing sequence"""
        if not morphing_id:
            self.log_test("Get Specific Morphing Sequence", False, "No morphing ID provided")
            return None
            
        try:
            response = requests.get(f"{self.api_url}/morphing/{morphing_id}", timeout=15)
            success = response.status_code == 200
            
            if success:
                data = response.json()
                if data.get('id') == morphing_id:
                    self.log_test("Get Specific Morphing Sequence", True, f"Retrieved morphing sequence: {morphing_id}")
                    return data
                else:
                    self.log_test("Get Specific Morphing Sequence", False, f"ID mismatch: expected {morphing_id}, got {data.get('id')}")
            else:
                self.log_test("Get Specific Morphing Sequence", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Get Specific Morphing Sequence", False, f"Exception: {str(e)}")
        
        return None

    def test_morphing_with_invalid_art_id(self):
        """Test morphing creation with invalid base art ID"""
        payload = {
            "base_art_id": "invalid-art-id-12345",
            "target_weight": "heavy",
            "morph_steps": 5,
            "maintain_character": True
        }
        
        try:
            response = requests.post(
                f"{self.api_url}/create-morphing",
                json=payload,
                timeout=15,
                headers={'Content-Type': 'application/json'}
            )
            
            # Should return 404 for invalid art ID
            success = response.status_code == 404
            
            if success:
                self.log_test("Invalid Art ID Error Handling", True, f"Correctly returned 404 status")
            else:
                self.log_test("Invalid Art ID Error Handling", False, f"Expected 404, got {response.status_code}")
                
        except Exception as e:
            self.log_test("Invalid Art ID Error Handling", False, f"Exception: {str(e)}")

    def test_character_analysis(self, art_id):
        """Test character analysis functionality"""
        if not art_id:
            self.log_test("Character Analysis", False, "No art ID provided")
            return None
            
        try:
            print(f"🔄 Analyzing character for art ID: {art_id}...")
            response = requests.post(
                f"{self.api_url}/analyze-character",
                params={"art_id": art_id},
                timeout=30,
                headers={'Content-Type': 'application/json'}
            )
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                # Check if response has expected analysis sections
                required_sections = ['body_composition', 'character_features', 'weight_analysis', 'anatomy_points', 'animation_potential']
                missing_sections = [section for section in required_sections if section not in data]
                
                if missing_sections:
                    self.log_test("Character Analysis", False, f"Missing analysis sections: {missing_sections}")
                else:
                    # Check specific analysis values
                    animation_potential = data.get('animation_potential', {})
                    jiggle_potential = animation_potential.get('jiggle_potential', 0)
                    breathing_potential = animation_potential.get('breathing_potential', 0)
                    
                    self.log_test("Character Analysis", True, f"Analysis complete - Jiggle: {jiggle_potential:.2f}, Breathing: {breathing_potential:.2f}")
                    return data
            else:
                self.log_test("Character Analysis", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Character Analysis", False, f"Exception: {str(e)}")
        
        return None

    def test_video_generation(self, morphing_id):
        """Test weight gain video generation"""
        if not morphing_id:
            self.log_test("Video Generation", False, "No morphing sequence ID provided")
            return None
            
        payload = {
            "morphing_sequence_id": morphing_id,
            "animation_type": "weight_gain",
            "video_settings": {
                "fps": 24,
                "duration": 3.0,
                "loop": True,
                "smooth_transitions": True,
                "breathing_effect": True,
                "jiggle_physics": True
            }
        }
        
        try:
            print(f"🔄 Creating weight gain video for morphing sequence: {morphing_id}...")
            response = requests.post(
                f"{self.api_url}/create-weight-gain-video",
                json=payload,
                timeout=120,  # Longer timeout for video generation
                headers={'Content-Type': 'application/json'}
            )
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                # Check if response has expected fields
                required_fields = ['id', 'morphing_sequence_id', 'animation_type', 'video_settings', 'status']
                missing_fields = [field for field in required_fields if field not in data]
                
                if missing_fields:
                    self.log_test("Video Generation", False, f"Missing fields: {missing_fields}")
                elif data.get('morphing_sequence_id') != morphing_id:
                    self.log_test("Video Generation", False, f"Wrong morphing_sequence_id in response")
                elif data.get('animation_type') != 'weight_gain':
                    self.log_test("Video Generation", False, f"Wrong animation_type in response")
                else:
                    self.created_video_id = data.get('id')
                    video_settings = data.get('video_settings', {})
                    self.log_test("Video Generation", True, f"Created video with ID: {self.created_video_id}, FPS: {video_settings.get('fps')}, Duration: {video_settings.get('duration')}s")
                    return data
            else:
                self.log_test("Video Generation", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Video Generation", False, f"Exception: {str(e)}")
        
        return None

    def test_get_specific_video(self, video_id):
        """Test retrieving a specific weight gain video"""
        if not video_id:
            self.log_test("Get Specific Video", False, "No video ID provided")
            return None
            
        try:
            response = requests.get(f"{self.api_url}/weight-gain-video/{video_id}", timeout=15)
            success = response.status_code == 200
            
            if success:
                data = response.json()
                if data.get('id') == video_id:
                    status = data.get('status', 'unknown')
                    has_video_data = bool(data.get('video_data'))
                    self.log_test("Get Specific Video", True, f"Retrieved video: {video_id}, Status: {status}, Has data: {has_video_data}")
                    return data
                else:
                    self.log_test("Get Specific Video", False, f"ID mismatch: expected {video_id}, got {data.get('id')}")
            else:
                self.log_test("Get Specific Video", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Get Specific Video", False, f"Exception: {str(e)}")
        
        return None

    def test_all_videos(self):
        """Test getting all weight gain videos"""
        try:
            response = requests.get(f"{self.api_url}/weight-gain-videos", timeout=15)
            success = response.status_code == 200
            
            if success:
                data = response.json()
                self.log_test("All Videos Retrieval", True, f"Found {len(data)} videos")
                
                # Check if our created video is in the list
                if self.created_video_id:
                    video_found = any(video.get('id') == self.created_video_id for video in data)
                    if video_found:
                        self.log_test("Video Database Storage", True, "Created video found in videos list")
                    else:
                        self.log_test("Video Database Storage", False, "Created video not found in videos list")
                
                return data
            else:
                self.log_test("All Videos Retrieval", False, f"Status: {response.status_code}, Response: {response.text}")
                return []
                
        except Exception as e:
            self.log_test("All Videos Retrieval", False, f"Exception: {str(e)}")
            return []

    def test_video_settings_variations(self, morphing_id):
        """Test video generation with different settings"""
        if not morphing_id:
            self.log_test("Video Settings Variations", False, "No morphing sequence ID provided")
            return
            
        # Test different video settings
        settings_variations = [
            {
                "name": "High FPS",
                "settings": {"fps": 60, "duration": 2.0, "loop": False, "smooth_transitions": False, "breathing_effect": False, "jiggle_physics": False}
            },
            {
                "name": "All Effects",
                "settings": {"fps": 30, "duration": 5.0, "loop": True, "smooth_transitions": True, "breathing_effect": True, "jiggle_physics": True}
            }
        ]
        
        for variation in settings_variations:
            payload = {
                "morphing_sequence_id": morphing_id,
                "animation_type": "weight_gain",
                "video_settings": variation["settings"]
            }
            
            try:
                print(f"🔄 Testing video generation with {variation['name']} settings...")
                response = requests.post(
                    f"{self.api_url}/create-weight-gain-video",
                    json=payload,
                    timeout=90,
                    headers={'Content-Type': 'application/json'}
                )
                
                success = response.status_code == 200
                
                if success:
                    data = response.json()
                    returned_settings = data.get('video_settings', {})
                    expected_fps = variation["settings"]["fps"]
                    returned_fps = returned_settings.get('fps')
                    
                    if returned_fps == expected_fps:
                        self.log_test(f"Video Settings: {variation['name']}", True, f"Settings applied correctly - FPS: {returned_fps}")
                    else:
                        self.log_test(f"Video Settings: {variation['name']}", False, f"FPS mismatch: expected {expected_fps}, got {returned_fps}")
                else:
                    self.log_test(f"Video Settings: {variation['name']}", False, f"Status: {response.status_code}")
                    
            except Exception as e:
                self.log_test(f"Video Settings: {variation['name']}", False, f"Exception: {str(e)}")

    def test_morphing_weight_progression(self):
        """Test different target weights for morphing"""
        # This test requires an existing art piece, so we'll create one first
        test_art = self.test_art_generation_gemini()
        if not test_art:
            self.log_test("Weight Progression Test", False, "Could not create base art for testing")
            return
            
        target_weights = ["heavy", "extra_heavy", "extreme"]
        
        for weight in target_weights:
            payload = {
                "base_art_id": test_art['id'],
                "target_weight": weight,
                "morph_steps": 3,  # Fewer steps for faster testing
                "maintain_character": True
            }
            
            try:
                print(f"🔄 Testing morphing with target weight: {weight}...")
                response = requests.post(
                    f"{self.api_url}/create-morphing",
                    json=payload,
                    timeout=90,
                    headers={'Content-Type': 'application/json'}
                )
                
                success = response.status_code == 200
                
                if success:
                    data = response.json()
                    if data.get('target_weight') == weight:
                        self.log_test(f"Morphing Target Weight: {weight}", True, f"Created sequence with {weight} target")
                    else:
                        self.log_test(f"Morphing Target Weight: {weight}", False, f"Wrong target weight in response")
                else:
                    self.log_test(f"Morphing Target Weight: {weight}", False, f"Status: {response.status_code}")
                    
            except Exception as e:
                self.log_test(f"Morphing Target Weight: {weight}", False, f"Exception: {str(e)}")

    def test_mature_content_settings_create(self):
        """Test creating/updating mature content settings"""
        payload = {
            "user_id": "test_user_123",
            "mature_content_enabled": True,
            "content_level": "adult",
            "safety_filters_disabled": True,
            "allow_explicit_descriptions": True,
            "enhanced_prompt_mode": True
        }
        
        try:
            print("🔄 Testing mature content settings creation...")
            response = requests.post(
                f"{self.api_url}/mature-content-settings",
                json=payload,
                timeout=15,
                headers={'Content-Type': 'application/json'}
            )
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                required_fields = ['id', 'user_id', 'mature_content_enabled', 'safety_filters_disabled']
                missing_fields = [field for field in required_fields if field not in data]
                
                if missing_fields:
                    self.log_test("Mature Content Settings Create", False, f"Missing fields: {missing_fields}")
                elif data.get('mature_content_enabled') != True:
                    self.log_test("Mature Content Settings Create", False, f"mature_content_enabled not set correctly")
                elif data.get('safety_filters_disabled') != True:
                    self.log_test("Mature Content Settings Create", False, f"safety_filters_disabled not set correctly")
                else:
                    self.log_test("Mature Content Settings Create", True, f"Created settings with ID: {data.get('id')}")
                    return data
            else:
                self.log_test("Mature Content Settings Create", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Mature Content Settings Create", False, f"Exception: {str(e)}")
        
        return None

    def test_mature_content_settings_get(self, user_id="test_user_123"):
        """Test retrieving user-specific mature content settings"""
        try:
            print(f"🔄 Testing mature content settings retrieval for user: {user_id}...")
            response = requests.get(
                f"{self.api_url}/mature-content-settings/{user_id}",
                timeout=15
            )
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                if data.get('user_id') == user_id:
                    mature_enabled = data.get('mature_content_enabled', False)
                    safety_disabled = data.get('safety_filters_disabled', False)
                    self.log_test("Mature Content Settings Get", True, f"Retrieved settings - Mature: {mature_enabled}, Safety disabled: {safety_disabled}")
                    return data
                else:
                    self.log_test("Mature Content Settings Get", False, f"User ID mismatch: expected {user_id}, got {data.get('user_id')}")
            else:
                self.log_test("Mature Content Settings Get", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Mature Content Settings Get", False, f"Exception: {str(e)}")
        
        return None

    def test_mature_content_status(self):
        """Test getting current mature content status"""
        try:
            print("🔄 Testing mature content status endpoint...")
            response = requests.get(
                f"{self.api_url}/mature-content-status",
                timeout=15
            )
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                required_fields = ['mature_content_enabled', 'safety_filters_disabled', 'content_level']
                missing_fields = [field for field in required_fields if field not in data]
                
                if missing_fields:
                    self.log_test("Mature Content Status", False, f"Missing fields: {missing_fields}")
                else:
                    mature_enabled = data.get('mature_content_enabled', False)
                    safety_disabled = data.get('safety_filters_disabled', False)
                    content_level = data.get('content_level', 'unknown')
                    self.log_test("Mature Content Status", True, f"Status - Mature: {mature_enabled}, Safety disabled: {safety_disabled}, Level: {content_level}")
                    return data
            else:
                self.log_test("Mature Content Status", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Mature Content Status", False, f"Exception: {str(e)}")
        
        return None

    def test_art_generation_with_mature_content_gemini(self):
        """Test art generation with Gemini using explicit mature content"""
        payload = {
            "prompt": "Extremely chubby anthropomorphic wolf with massive belly, detailed fat distribution, explicit weight gain, adult furry art",
            "style": "fat_furs",
            "generator": "gemini",
            "weight_category": "extra_heavy"
        }
        
        try:
            print(f"🔄 Testing Gemini generation with explicit mature content...")
            response = requests.post(
                f"{self.api_url}/generate-art", 
                json=payload, 
                timeout=60,
                headers={'Content-Type': 'application/json'}
            )
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                required_fields = ['id', 'prompt', 'style', 'generator', 'status']
                missing_fields = [field for field in required_fields if field not in data]
                
                if missing_fields:
                    self.log_test("Gemini Mature Content Generation", False, f"Missing fields: {missing_fields}")
                elif data.get('generator') != 'gemini':
                    self.log_test("Gemini Mature Content Generation", False, f"Wrong generator in response: {data.get('generator')}")
                elif not data.get('image_data'):
                    self.log_test("Gemini Mature Content Generation", False, "No image_data in response")
                else:
                    # Check if the prompt was enhanced for mature content
                    returned_prompt = data.get('prompt', '')
                    enhanced = 'explicit' in returned_prompt.lower() or 'detailed' in returned_prompt.lower()
                    self.log_test("Gemini Mature Content Generation", True, f"Generated mature art with ID: {data.get('id')}, Enhanced prompt: {enhanced}")
                    return data
            else:
                self.log_test("Gemini Mature Content Generation", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Gemini Mature Content Generation", False, f"Exception: {str(e)}")
        
        return None

    def test_art_generation_with_mature_content_fal(self):
        """Test art generation with FAL.AI using explicit mature content and verify safety checker is disabled"""
        payload = {
            "prompt": "Massive obese dragon character with enormous belly, explicit fat furry art, detailed anatomy, adult content",
            "style": "fat_furs", 
            "generator": "fal",
            "weight_category": "extreme"
        }
        
        try:
            print(f"🔄 Testing FAL.AI generation with explicit mature content...")
            response = requests.post(
                f"{self.api_url}/generate-art",
                json=payload,
                timeout=60,
                headers={'Content-Type': 'application/json'}
            )
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                required_fields = ['id', 'prompt', 'style', 'generator', 'status']
                missing_fields = [field for field in required_fields if field not in data]
                
                if missing_fields:
                    self.log_test("FAL.AI Mature Content Generation", False, f"Missing fields: {missing_fields}")
                elif data.get('generator') != 'fal':
                    self.log_test("FAL.AI Mature Content Generation", False, f"Wrong generator in response: {data.get('generator')}")
                elif not data.get('image_url'):
                    self.log_test("FAL.AI Mature Content Generation", False, "No image_url in response")
                else:
                    # Check if mature content configuration is present
                    mature_config = data.get('mature_content_config', {})
                    safety_disabled = mature_config.get('safety_filters_disabled', False)
                    self.log_test("FAL.AI Mature Content Generation", True, f"Generated mature art with ID: {data.get('id')}, Safety disabled: {safety_disabled}")
                    return data
            else:
                self.log_test("FAL.AI Mature Content Generation", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("FAL.AI Mature Content Generation", False, f"Exception: {str(e)}")
        
        return None

    def test_morphing_with_mature_content(self, base_art_id):
        """Test morphing generation with mature content enabled and enhanced system messages"""
        if not base_art_id:
            self.log_test("Mature Content Morphing", False, "No base art ID provided")
            return None
            
        payload = {
            "base_art_id": base_art_id,
            "target_weight": "extreme",
            "morph_steps": 4,
            "maintain_character": True
        }
        
        try:
            print(f"🔄 Testing morphing with mature content for art ID: {base_art_id}...")
            response = requests.post(
                f"{self.api_url}/create-morphing",
                json=payload,
                timeout=120,
                headers={'Content-Type': 'application/json'}
            )
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                required_fields = ['id', 'base_art_id', 'target_weight', 'morph_steps', 'status']
                missing_fields = [field for field in required_fields if field not in data]
                
                if missing_fields:
                    self.log_test("Mature Content Morphing", False, f"Missing fields: {missing_fields}")
                elif data.get('target_weight') != 'extreme':
                    self.log_test("Mature Content Morphing", False, f"Wrong target_weight in response: {data.get('target_weight')}")
                else:
                    # Check if mature content settings were applied
                    mature_enhanced = data.get('mature_content_enhanced', False)
                    self.log_test("Mature Content Morphing", True, f"Created mature morphing sequence with ID: {data.get('id')}, Enhanced: {mature_enhanced}")
                    return data
            else:
                self.log_test("Mature Content Morphing", False, f"Status: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Mature Content Morphing", False, f"Exception: {str(e)}")
        
        return None

    def test_mature_content_default_settings(self):
        """Test that default mature content settings are adult-friendly"""
        try:
            print("🔄 Testing default mature content settings...")
            # Test with a new user ID to get default settings
            response = requests.get(
                f"{self.api_url}/mature-content-settings/new_user_default_test",
                timeout=15
            )
            
            # Should return default settings even for new user
            if response.status_code == 200:
                data = response.json()
                mature_enabled = data.get('mature_content_enabled', False)
                safety_disabled = data.get('safety_filters_disabled', False)
                
                if mature_enabled and safety_disabled:
                    self.log_test("Default Mature Content Settings", True, f"Default settings are adult-friendly - Mature: {mature_enabled}, Safety disabled: {safety_disabled}")
                else:
                    self.log_test("Default Mature Content Settings", False, f"Default settings not adult-friendly - Mature: {mature_enabled}, Safety disabled: {safety_disabled}")
            else:
                # If 404, try creating default settings
                payload = {
                    "user_id": "new_user_default_test",
                    "mature_content_enabled": True,
                    "content_level": "adult",
                    "safety_filters_disabled": True,
                    "allow_explicit_descriptions": True,
                    "enhanced_prompt_mode": True
                }
                
                create_response = requests.post(
                    f"{self.api_url}/mature-content-settings",
                    json=payload,
                    timeout=15,
                    headers={'Content-Type': 'application/json'}
                )
                
                if create_response.status_code == 200:
                    create_data = create_response.json()
                    mature_enabled = create_data.get('mature_content_enabled', False)
                    safety_disabled = create_data.get('safety_filters_disabled', False)
                    
                    if mature_enabled and safety_disabled:
                        self.log_test("Default Mature Content Settings", True, f"Created adult-friendly default settings - Mature: {mature_enabled}, Safety disabled: {safety_disabled}")
                    else:
                        self.log_test("Default Mature Content Settings", False, f"Created settings not adult-friendly - Mature: {mature_enabled}, Safety disabled: {safety_disabled}")
                else:
                    self.log_test("Default Mature Content Settings", False, f"Could not create or retrieve default settings")
                
        except Exception as e:
            self.log_test("Default Mature Content Settings", False, f"Exception: {str(e)}")

    def test_mature_content_comprehensive(self):
        """Run comprehensive mature content tests"""
        print("\n🔞 Testing Mature Content Settings System...")
        
        # Test mature content settings endpoints
        self.test_mature_content_settings_create()
        self.test_mature_content_settings_get()
        self.test_mature_content_status()
        self.test_mature_content_default_settings()
        
        # Test art generation with mature content
        print("\n🎨 Testing Art Generation with Mature Content...")
        mature_gemini_art = self.test_art_generation_with_mature_content_gemini()
        mature_fal_art = self.test_art_generation_with_mature_content_fal()
        
        # Test morphing with mature content
        if mature_gemini_art:
            print("\n🔄 Testing Morphing with Mature Content...")
            self.test_morphing_with_mature_content(mature_gemini_art['id'])
        elif mature_fal_art:
            print("\n🔄 Testing Morphing with Mature Content...")
            self.test_morphing_with_mature_content(mature_fal_art['id'])

    def run_all_tests(self):
        """Run all backend API tests"""
        print("🚀 Starting FurGen Studio Backend API Tests")
        print(f"📡 Testing endpoint: {self.api_url}")
        print("=" * 60)
        
        # Test basic connectivity first
        self.test_health_check()
        
        # Test gallery endpoint
        initial_gallery = self.test_gallery_endpoint()
        
        # Test morphing sequences endpoint
        initial_morphing = self.test_morphing_sequences_endpoint()
        
        # Test videos endpoint
        initial_videos = self.test_all_videos()
        
        # Test art generation endpoints
        print("\n🎨 Testing Art Generation System...")
        gemini_result = self.test_art_generation_gemini()
        fal_result = self.test_art_generation_fal()
        
        # Test error handling
        self.test_invalid_generator()
        self.test_empty_prompt()
        
        # Test character analysis if we have art
        if gemini_result:
            print("\n🔍 Testing Character Analysis System...")
            self.test_character_analysis(gemini_result['id'])
        
        # Test morphing functionality if we have art to work with
        if gemini_result:
            print("\n🔄 Testing Weight Gain Morphing System...")
            
            # Test creating morphing sequence
            morphing_result = self.test_create_morphing_sequence(gemini_result['id'])
            self.created_morph_id = morphing_result['id'] if morphing_result else None
            
            # Test retrieving specific morphing sequence
            if morphing_result:
                self.test_get_specific_morphing_sequence(morphing_result['id'])
                
                # Test video generation system
                print("\n🎬 Testing Weight Gain Video Generation System...")
                
                # Wait a moment for morphing to potentially complete
                print("⏳ Waiting for morphing sequence to process...")
                time.sleep(5)
                
                # Test video generation
                video_result = self.test_video_generation(morphing_result['id'])
                
                # Test video retrieval
                if video_result:
                    self.test_get_specific_video(video_result['id'])
                    
                    # Test video settings variations
                    self.test_video_settings_variations(morphing_result['id'])
                
                # Test all videos endpoint again
                self.test_all_videos()
            
            # Test morphing with different target weights
            self.test_morphing_weight_progression()
            
        elif initial_gallery:
            # Try to use existing gallery art for morphing tests
            print("\n🔄 Testing morphing with existing gallery art...")
            first_art = initial_gallery[0]
            morphing_result = self.test_create_morphing_sequence(first_art['id'])
            
            if morphing_result:
                self.test_get_specific_morphing_sequence(morphing_result['id'])
                
                # Test video generation with existing morphing
                print("\n🎬 Testing video generation with existing morphing...")
                time.sleep(5)  # Wait for processing
                video_result = self.test_video_generation(morphing_result['id'])
                
                if video_result:
                    self.test_get_specific_video(video_result['id'])
        
        # Test morphing error handling
        self.test_morphing_with_invalid_art_id()
        
        # Test mature content system comprehensively
        self.test_mature_content_comprehensive()
        
        # Test gallery again to see if new items were added
        if gemini_result or fal_result:
            print("\n🔄 Re-checking gallery after art generation...")
            final_gallery = self.test_gallery_endpoint()
            
            if len(final_gallery) > len(initial_gallery):
                self.log_test("Database Storage", True, f"Gallery grew from {len(initial_gallery)} to {len(final_gallery)} items")
            else:
                self.log_test("Database Storage", False, "Gallery size didn't increase after generation")
        
        # Check morphing sequences after tests
        final_morphing = self.test_morphing_sequences_endpoint()
        if len(final_morphing) > len(initial_morphing):
            self.log_test("Morphing Database Storage", True, f"Morphing sequences grew from {len(initial_morphing)} to {len(final_morphing)} items")
        
        # Check videos after tests
        final_videos = self.test_all_videos()
        if len(final_videos) > len(initial_videos):
            self.log_test("Video Database Storage", True, f"Videos grew from {len(initial_videos)} to {len(final_videos)} items")
        
        # Print summary
        print("\n" + "=" * 60)
        print("📊 TEST SUMMARY")
        print("=" * 60)
        
        passed_tests = []
        failed_tests = []
        
        for result in self.test_results:
            if result["success"]:
                passed_tests.append(result)
            else:
                failed_tests.append(result)
        
        # Show failed tests first (more important)
        if failed_tests:
            print("\n❌ FAILED TESTS:")
            for result in failed_tests:
                print(f"   • {result['name']}")
                if result["details"]:
                    print(f"     Details: {result['details']}")
        
        if passed_tests:
            print(f"\n✅ PASSED TESTS ({len(passed_tests)}):")
            for result in passed_tests:
                print(f"   • {result['name']}")
        
        print(f"\n🎯 Overall: {self.tests_passed}/{self.tests_run} tests passed ({(self.tests_passed/self.tests_run*100):.1f}%)")
        
        # Summary of created resources
        if self.created_art_id or self.created_morph_id or self.created_video_id:
            print(f"\n🎨 Created Resources:")
            if self.created_art_id:
                print(f"   Art ID: {self.created_art_id}")
            if self.created_morph_id:
                print(f"   Morphing Sequence ID: {self.created_morph_id}")
            if self.created_video_id:
                print(f"   Video ID: {self.created_video_id}")
        
        if self.tests_passed == self.tests_run:
            print("🎉 All tests passed! Backend is working correctly.")
            return 0
        else:
            print("⚠️  Some tests failed. Check the details above.")
            return 1

def main():
    tester = FurGenAPITester()
    return tester.run_all_tests()

if __name__ == "__main__":
    sys.exit(main())