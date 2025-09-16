#!/usr/bin/env python3
import requests
import json

# Test configuration
BASE_URL = "https://creative-fur-gen.preview.emergentagent.com"
API_URL = f"{BASE_URL}/api"

def test_basic_endpoints():
    """Test basic API endpoints quickly"""
    print("🚀 Quick Backend API Test for FurGen Studio")
    print("=" * 50)
    
    tests = []
    
    # Test 1: Health check
    try:
        response = requests.get(f"{API_URL}/", timeout=5)
        if response.status_code == 200:
            tests.append(("✅", "Health Check", "API is responding"))
        else:
            tests.append(("❌", "Health Check", f"Status: {response.status_code}"))
    except Exception as e:
        tests.append(("❌", "Health Check", f"Error: {str(e)}"))
    
    # Test 2: Gallery endpoint
    try:
        response = requests.get(f"{API_URL}/gallery", timeout=10)
        if response.status_code == 200:
            data = response.json()
            tests.append(("✅", "Gallery Endpoint", f"Found {len(data)} artworks"))
            gallery_data = data
        else:
            tests.append(("❌", "Gallery Endpoint", f"Status: {response.status_code}"))
            gallery_data = []
    except Exception as e:
        tests.append(("❌", "Gallery Endpoint", f"Error: {str(e)}"))
        gallery_data = []
    
    # Test 3: Morphing sequences endpoint
    try:
        response = requests.get(f"{API_URL}/morphing", timeout=10)
        if response.status_code == 200:
            data = response.json()
            tests.append(("✅", "Morphing Sequences", f"Found {len(data)} sequences"))
            morphing_data = data
        else:
            tests.append(("❌", "Morphing Sequences", f"Status: {response.status_code}"))
            morphing_data = []
    except Exception as e:
        tests.append(("❌", "Morphing Sequences", f"Error: {str(e)}"))
        morphing_data = []
    
    # Test 4: Create morphing sequence (if we have gallery data)
    if gallery_data:
        try:
            first_art = gallery_data[0]
            payload = {
                "base_art_id": first_art['id'],
                "target_weight": "heavy",
                "morph_steps": 3,
                "maintain_character": True
            }
            
            response = requests.post(
                f"{API_URL}/create-morphing",
                json=payload,
                timeout=30,
                headers={'Content-Type': 'application/json'}
            )
            
            if response.status_code == 200:
                data = response.json()
                tests.append(("✅", "Create Morphing", f"Created sequence: {data.get('id', 'Unknown')}"))
                
                # Test 5: Get specific morphing sequence
                if 'id' in data:
                    try:
                        response = requests.get(f"{API_URL}/morphing/{data['id']}", timeout=10)
                        if response.status_code == 200:
                            tests.append(("✅", "Get Morphing by ID", "Successfully retrieved"))
                        else:
                            tests.append(("❌", "Get Morphing by ID", f"Status: {response.status_code}"))
                    except Exception as e:
                        tests.append(("❌", "Get Morphing by ID", f"Error: {str(e)}"))
            else:
                tests.append(("❌", "Create Morphing", f"Status: {response.status_code}"))
                
        except Exception as e:
            tests.append(("❌", "Create Morphing", f"Error: {str(e)}"))
    else:
        tests.append(("⚠️", "Create Morphing", "Skipped - No gallery data"))
    
    # Test 6: Error handling - invalid art ID
    try:
        payload = {
            "base_art_id": "invalid-id-12345",
            "target_weight": "heavy",
            "morph_steps": 3,
            "maintain_character": True
        }
        
        response = requests.post(
            f"{API_URL}/create-morphing",
            json=payload,
            timeout=10,
            headers={'Content-Type': 'application/json'}
        )
        
        if response.status_code == 404:
            tests.append(("✅", "Error Handling", "Correctly returned 404 for invalid ID"))
        else:
            tests.append(("❌", "Error Handling", f"Expected 404, got {response.status_code}"))
            
    except Exception as e:
        tests.append(("❌", "Error Handling", f"Error: {str(e)}"))
    
    # Print results
    print("\n📊 Test Results:")
    print("-" * 50)
    for status, test_name, details in tests:
        print(f"{status} {test_name}: {details}")
    
    # Summary
    passed = sum(1 for status, _, _ in tests if status == "✅")
    total = len(tests)
    print(f"\n🎯 Summary: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All backend tests passed!")
        return True
    else:
        print("⚠️ Some tests failed - check details above")
        return False

if __name__ == "__main__":
    test_basic_endpoints()