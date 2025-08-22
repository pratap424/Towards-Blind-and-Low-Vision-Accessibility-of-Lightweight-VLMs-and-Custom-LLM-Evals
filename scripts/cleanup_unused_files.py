#!/usr/bin/env python3
"""
Cleanup script to identify and optionally remove unused files from the repository.
This script helps maintain a clean codebase by identifying files that are not part of the main research.
"""

import os
import json
from pathlib import Path
from typing import List, Set

# Files that are definitely part of the research (based on comprehensive analysis)
RESEARCH_FILES = {
    # Core model files (6 files)
    'prompt_AD.py',
    'prompt_HA.py', 
    'prompt_HA_AD.py',
    'smolonlyPrompt.py',
    'smolvlmPAD.py',
    'smolvlmPAD (1).py',
    
    # Evaluation files (7 files)
    'customMetric.py',
    'customMetirc_2.2B.py',
    'video_description_generator.py',
    'cmc_ACaps_WAD.py',
    'cmc_charades_Csv.py',
    'cmc_chardes_wad.py',
    'custommetric_csv.py',
    
    # Analysis and metrics files (3 files)
    'untitled13.py',
    'Untitled13.ipynb',
    'inference_video.py',
    
    # Essential data files
    'AvCaps_Qwen.json',
    'Charades_Qwen.json',
    'prompt_AD_HA_AVCaps.json',
    'prompt+HA+AD(charades).json',
    'prompt_AD_CHARDES.json',
    'Prompt_AD_HA_Charades_500.json',
    'avcaps_smol2b_descriptions_PADH.json',
    'charades_smol2b_descriptions_WAD.json',
    'charades_smol2b_descriptions_with_PADH.csv',
    'charades_smol2b_descriptions_with_PADH (1).csv',
    
    # Result files mentioned in paper (15+ files)
    'AVCapsWAD_CS.json',
    'AVCaps_2.2B_PAHD_CustomMetric.json',
    'Charades_CustomMetric_PADH_SMOL2.2.json',
    'charades_evaluation_results_WAD_SMOL2.2.json',
    'charades_smol500_PAD_CM.json',
    'Charades_Smol500_PHAD_CM.json',
    'SMOL500_PHAD_CM.json',
    'ourmetric_Charades_2b_Padh.json',
    'ourmetric_CHarades_500_PADH.json',
    'ourmetrics_AVCaps_PHAD_500.json',
    'ourmetri_AVCaps_2.2_PADH_CM.json',
    
    # Analysis data files
    'HA_Charades.csv',
    'quant - Sheet1.csv',
    'quant - Sheet1 (1).csv',
    'Copy of quant - Sheet1.csv',
    'Copy of quant - Sheet1 (1).csv',
    'lat - Sheet1.csv',
    'lat - Sheet1 (1).csv',
    'lat - Sheet1 (2).csv',
    
    # Paper and documentation
    'ICVGIP_2025.pdf',
    'ICVGIP_2025 (1).pdf',
    'Sushovan - ICVGIP_2025 (3) (2).pdf',
    'table_latex.tex',
    
    # Analysis files
    'HA_Charades.csv',
    'quant - Sheet1.csv',
    'quant - Sheet1 (1).csv',
    'lat - Sheet1.csv',
    'lat - Sheet1 (1).csv',
    'lat - Sheet1 (2).csv',
    'Copy of quant - Sheet1.csv',
    'Copy of quant - Sheet1 (1).csv',
    
    # Jupyter notebook
    'Untitled13.ipynb',
    'untitled13.py'
}

# Files that are likely unused or system files
UNUSED_FILES = {
    # System/installation files
    'ffmpeg-release-amd64-static.tar.xz',
    'Miniconda3-latest-Linux-x86_64.sh',
    'Miniconda3-latest-Linux-x86_64.sh.1',
    'openssl-3.1.3.tar.gz',
    'Python-3.12.4.tgz',
    'PlagiarismCheckerX_Setup.exe',
    
    # Media files (likely test files)
    'WhatsApp Image 2025-08-08 at 12.08.22.jpeg',
    'WhatsApp Video 2025-08-08 at 11.35.20.mp4',
    'gpt-oss-20b.svg',
    
    # Potentially outdated data files
    '0BXRP_enhanced_description.json',
    'outdoor_descriptions.json',
    '364.pdf'
}

def analyze_directory(directory: str = ".") -> dict:
    """Analyze the directory structure and categorize files."""
    
    all_files = []
    for root, dirs, files in os.walk(directory):
        # Skip hidden directories and common ignore patterns
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ['__pycache__', 'node_modules', 'venv']]
        
        for file in files:
            if not file.startswith('.'):
                rel_path = os.path.relpath(os.path.join(root, file), directory)
                all_files.append(rel_path)
    
    # Categorize files
    research_files = []
    unused_files = []
    unknown_files = []
    
    for file_path in all_files:
        filename = os.path.basename(file_path)
        
        if filename in RESEARCH_FILES:
            research_files.append(file_path)
        elif filename in UNUSED_FILES:
            unused_files.append(file_path)
        else:
            unknown_files.append(file_path)
    
    return {
        'research_files': research_files,
        'unused_files': unused_files,
        'unknown_files': unknown_files,
        'total_files': len(all_files)
    }

def print_analysis(analysis: dict):
    """Print the analysis results."""
    
    print("📊 Repository File Analysis")
    print("=" * 50)
    print(f"Total files found: {analysis['total_files']}")
    print(f"Research files: {len(analysis['research_files'])}")
    print(f"Unused files: {len(analysis['unused_files'])}")
    print(f"Unknown files: {len(analysis['unknown_files'])}")
    print()
    
    if analysis['research_files']:
        print("✅ Research Files (Keep these):")
        for file in sorted(analysis['research_files']):
            print(f"   {file}")
        print()
    
    if analysis['unused_files']:
        print("❌ Unused Files (Safe to remove):")
        for file in sorted(analysis['unused_files']):
            print(f"   {file}")
        print()
    
    if analysis['unknown_files']:
        print("❓ Unknown Files (Review manually):")
        for file in sorted(analysis['unknown_files']):
            print(f"   {file}")
        print()

def create_gitignore():
    """Create or update .gitignore file with common patterns."""
    
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual environments
venv/
env/
ENV/

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Logs
*.log
logs/

# Temporary files
*.tmp
*.temp
*.bak

# Large files (add specific large files here)
*.tar.xz
*.sh.1
*.tgz
*.exe

# Media files (if not needed for research)
*.jpeg
*.jpg
*.png
*.mp4
*.avi
*.mov

# Model checkpoints (if too large)
*_checkpoint.json
checkpoints/

# Results (if too large for git)
results/
output/
"""
    
    with open('.gitignore', 'w') as f:
        f.write(gitignore_content)
    
    print("📝 Created/updated .gitignore file")

def main():
    """Main function."""
    
    print("🧹 Repository Cleanup Analysis")
    print("=" * 40)
    
    # Analyze current directory
    analysis = analyze_directory()
    
    # Print analysis
    print_analysis(analysis)
    
    # Ask user what to do
    if analysis['unused_files']:
        print("🤔 What would you like to do with unused files?")
        print("1. List them only (default)")
        print("2. Move them to a 'unused' folder")
        print("3. Delete them permanently")
        print("4. Create .gitignore to ignore them")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == "2":
            # Move to unused folder
            unused_dir = Path("unused")
            unused_dir.mkdir(exist_ok=True)
            
            for file_path in analysis['unused_files']:
                src = Path(file_path)
                dst = unused_dir / src.name
                
                if src.exists():
                    src.rename(dst)
                    print(f"Moved: {file_path} -> {dst}")
            
            print(f"\n✅ Moved {len(analysis['unused_files'])} files to 'unused' folder")
        
        elif choice == "3":
            confirm = input("⚠️  Are you sure you want to delete these files permanently? (yes/no): ")
            if confirm.lower() == 'yes':
                for file_path in analysis['unused_files']:
                    file_obj = Path(file_path)
                    if file_obj.exists():
                        file_obj.unlink()
                        print(f"Deleted: {file_path}")
                
                print(f"\n✅ Deleted {len(analysis['unused_files'])} files")
            else:
                print("❌ Deletion cancelled")
        
        elif choice == "4":
            create_gitignore()
    
    # Recommendations
    print("\n💡 Recommendations:")
    print("1. Keep all research files - they are essential for reproducibility")
    print("2. Review unknown files manually to determine their importance")
    print("3. Consider using Git LFS for large data files")
    print("4. Document the purpose of any custom files in README")
    print("5. Use .gitignore to exclude temporary and system files")
    
    # Generate file manifest
    manifest = {
        'analysis_date': str(Path().resolve()),
        'total_files': analysis['total_files'],
        'file_categories': {
            'research': analysis['research_files'],
            'unused': analysis['unused_files'],
            'unknown': analysis['unknown_files']
        }
    }
    
    with open('file_manifest.json', 'w') as f:
        json.dump(manifest, f, indent=2)
    
    print(f"\n📋 File manifest saved to 'file_manifest.json'")

if __name__ == "__main__":
    main()