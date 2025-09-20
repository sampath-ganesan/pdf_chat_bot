import ollama

def ensure_ollama_model(model_name: str) -> str:
    """
    Ensure the Ollama model is downloaded and available.
    Returns the model name that will be used.
    """
    import subprocess
    import os

    OLLAMA_MODELS_PATH = "D:\\ollama\\models"
    
    try:
        print(f"Checking for model {model_name}...")
        # First try to list available models
        try:
            models = ollama.list()
            available_models = []
            if isinstance(models, dict) and 'models' in models:
                for model in models['models']:
                    if isinstance(model, dict) and 'name' in model:
                        available_models.append(model['name'])
            print("Available models:", available_models if available_models else "None")
            
            # Check if model exists locally
            if model_name in available_models:
                print(f"Model {model_name} found locally")
                return model_name
        except Exception as e:
            print(f"Warning: Could not list models: {e}")
            
        print(f"Model not found in Ollama. Checking local files in {OLLAMA_MODELS_PATH}")
        
        if os.path.exists(OLLAMA_MODELS_PATH):
            try:                
                # Create model directory
                user_model_dir = os.path.expanduser("~/.ollama/models")
                os.makedirs(user_model_dir, exist_ok=True)
                
                # Copy model files
                import shutil
                for item in os.listdir(OLLAMA_MODELS_PATH):
                    src = os.path.join(OLLAMA_MODELS_PATH, item)
                    dst = os.path.join(user_model_dir, item)
                    if os.path.isdir(src):
                        shutil.copytree(src, dst, dirs_exist_ok=True)
                    else:
                        shutil.copy2(src, dst)
                
                # Start Ollama server
                subprocess.Popen(["ollama", "serve"])
                import time
                time.sleep(5)  # Wait for server to start
                
                print(f"Successfully linked existing model files")
                return model_name
                
            except Exception as e:
                print(f"Error linking model files: {str(e)}")
                
        # If we get here, try regular download
        print("Downloading model...")
        ollama.pull(model_name)
        print(f"Successfully downloaded {model_name}")
        return model_name
        
    except Exception as e:
        raise Exception(
            f"Failed to initialize {model_name}.\n"
            f"Error: {str(e)}\n"
            "Please ensure:\n"
            "1. Ollama server is running (ollama serve)\n"
            "2. You have a stable internet connection\n"
            f"3. The model files in {OLLAMA_MODELS_PATH} are complete"
        )
