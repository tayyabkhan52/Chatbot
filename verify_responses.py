#!/usr/bin/env python3
"""
Verification script for testing chatbot responses after deployment merge.
Tests 5 representative prompts to ensure chatbot behavior is preserved.

Usage:
1. Set OPENAI_API_KEY environment variable
2. Run: python verify_responses.py
"""

import os
import json
import sys
from datetime import datetime

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_queries():
    """Test 5 representative queries to verify chatbot behavior"""
    
    # Check environment
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY environment variable required")
        print("Set it with: export OPENAI_API_KEY='your-key-here'")
        return False
    
    try:
        # Import the process_query function from new (2).py
        import importlib.util
        spec = importlib.util.spec_from_file_location("new2", "new (2).py")
        new2_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(new2_module)
        process_query = new2_module.process_query
    except Exception as e:
        print(f"ERROR: Failed to import process_query from new (2).py: {e}")
        return False
    
    # Test queries
    test_cases = [
        {
            "query": "plumber in Lahore",
            "expected_state": "complete",
            "description": "Service + location provided - should return providers"
        },
        {
            "query": "electrician near me",
            "expected_state": "need_location",
            "description": "Service provided, location missing - should ask for location"
        },
        {
            "query": "hello",
            "expected_state": "redirect",
            "description": "Greeting - should redirect to services"
        },
        {
            "query": "find me a doctor",
            "expected_state": "need_location",
            "description": "Service provided, location missing - should ask for location"
        },
        {
            "query": "show me 10 mechanics in Karachi",
            "expected_state": "complete",
            "description": "Service + location + count - should return 10 providers"
        }
    ]
    
    print("=" * 60)
    print("CHATBOT VERIFICATION TEST")
    print("=" * 60)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Testing {len(test_cases)} representative queries...\n")
    
    results = []
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"Test {i}/5: {test_case['description']}")
        print(f"Query: '{test_case['query']}'")
        
        try:
            # Process query
            result = process_query(test_case['query'])
            
            # Validate response structure
            required_keys = ['valid', 'message', 'state', 'providers', 'suggestions', 'ai_data']
            missing_keys = [key for key in required_keys if key not in result]
            
            if missing_keys:
                print(f"❌ FAIL: Missing required keys: {missing_keys}")
                results.append(False)
                continue
            
            # Check expected state
            actual_state = result.get('state')
            expected_state = test_case['expected_state']
            
            if actual_state == expected_state:
                print(f"✅ PASS: State = {actual_state}")
                
                # Additional checks
                if actual_state == "complete":
                    provider_count = len(result.get('providers', []))
                    if test_case['query'].startswith("show me 10"):
                        if provider_count == 10:
                            print(f"✅ PASS: Provider count = {provider_count}")
                        else:
                            print(f"⚠️  WARNING: Expected 10 providers, got {provider_count}")
                    else:
                        print(f"✅ PASS: Provider count = {provider_count}")
                
                results.append(True)
            else:
                print(f"❌ FAIL: Expected state '{expected_state}', got '{actual_state}'")
                results.append(False)
            
            # Print response summary
            print(f"Response: {result.get('message', '')[:100]}...")
            
        except Exception as e:
            print(f"❌ ERROR: {e}")
            results.append(False)
        
        print("-" * 40)
    
    # Summary
    passed = sum(results)
    total = len(results)
    print(f"\nVERIFICATION SUMMARY:")
    print(f"Passed: {passed}/{total}")
    print(f"Success Rate: {passed/total*100:.1f}%")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED - Chatbot behavior preserved!")
        return True
    else:
        print("⚠️  Some tests failed - Review chatbot behavior")
        return False

if __name__ == "__main__":
    success = test_queries()
    sys.exit(0 if success else 1)
