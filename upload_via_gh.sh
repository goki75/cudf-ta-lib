#!/bin/bash
# Alternative GitHub upload method using gh CLI

echo "=========================================="
echo "  UPLOAD VIA GITHUB CLI (EASIEST)"
echo "=========================================="
echo ""

# Check if gh is installed
if ! command -v gh &> /dev/null; then
    echo "❌ GitHub CLI (gh) not installed"
    echo ""
    echo "Install it first:"
    echo "  sudo apt install gh    (Ubuntu/Debian)"
    echo "  brew install gh        (Mac)"
    echo ""
    echo "Then run: gh auth login"
    exit 1
fi

echo "✅ GitHub CLI found"
echo ""

# Check if logged in
if ! gh auth status &> /dev/null; then
    echo "🔑 Logging into GitHub..."
    gh auth login
fi

cd /home/goki/Desktop/ta/cudf-ta-lib

echo ""
echo "Pushing to GitHub using gh CLI..."
gh repo create goki75/cudf-ta-lib --public --source=. --remote=origin --push

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ SUCCESS!"
    echo "Visit: https://github.com/goki75/cudf-ta-lib"
else
    echo ""
    echo "❌ Failed. Trying alternative method..."
    
    # Try manual push
    echo ""
    echo "Attempting manual push..."
    git push -u origin main
fi
