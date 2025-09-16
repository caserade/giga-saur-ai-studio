import requests
import sys
import json
import time
from datetime import datetime

class FurGenAPITester:
    def __init__(self, base_url="https://creative-fur-gen.preview.emergentagent.com"):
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
        
        # Test art generation endpoints
        gemini_result = self.test_art_generation_gemini()
        fal_result = self.test_art_generation_fal()
        
        # Test error handling
        self.test_invalid_generator()
        self.test_empty_prompt()
        
        # Test morphing functionality if we have art to work with
        if gemini_result:
            print("\n🔄 Testing Weight Gain Morphing System...")
            
            # Test creating morphing sequence
            morphing_result = self.test_create_morphing_sequence(gemini_result['id'])
            
            # Test retrieving specific morphing sequence
            if morphing_result:
                self.test_get_specific_morphing_sequence(morphing_result['id'])
            
            # Test morphing with different target weights
            self.test_morphing_weight_progression()
            
        elif initial_gallery:
            # Try to use existing gallery art for morphing tests
            print("\n🔄 Testing morphing with existing gallery art...")
            first_art = initial_gallery[0]
            morphing_result = self.test_create_morphing_sequence(first_art['id'])
            
            if morphing_result:
                self.test_get_specific_morphing_sequence(morphing_result['id'])
        
        # Test morphing error handling
        self.test_morphing_with_invalid_art_id()
        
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
        
        # Print summary
        print("\n" + "=" * 60)
        print("📊 TEST SUMMARY")
        print("=" * 60)
        
        for result in self.test_results:
            status = "✅ PASS" if result["success"] else "❌ FAIL"
            print(f"{status} - {result['name']}")
            if not result["success"] and result["details"]:
                print(f"    Details: {result['details']}")
        
        print(f"\n🎯 Overall: {self.tests_passed}/{self.tests_run} tests passed")
        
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