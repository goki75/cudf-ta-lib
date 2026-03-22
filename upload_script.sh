#!/bin/bash
# cudf-ta-lib GitHub Upload Script
# Usage: ./upload_script.sh YOUR_GITHUB_USERNAME

if [ -z "$1" ]; then
    echo "❌ Error: Please provide your GitHub username"
    echo "Usage: ./upload_script.sh YOUR_USERNAME"
    exit 1
fi

USERNAME=$1
REPO_URL="https://github.com/$USERNAME/cudf-ta-lib"

echo "=========================================="
echo "  CUDF-TA-LIB GITHUB UPLOAD"
echo "=========================================="
echo ""
echo "GitHub Username: $USERNAME"
echo "Repository URL: $REPO_URL"
echo ""

# Check if we're in the right directory
if [ ! -f "README.md" ]; then
    echo "❌ Error: README.md not found. Are you in the cudf-ta-lib directory?"
    exit 1
fi

echo "Step 1: Checking git status..."
git status --short
if [ $? -ne 0 ]; then
    echo "❌ Error: Not a git repository"
    exit 1
fi

echo ""
echo "Step 2: Checking current remotes..."
git remote -v

echo ""
echo "Step 3: Adding GitHub remote..."
git remote remove origin 2>/dev/null  # Remove if exists
git remote add origin "$REPO_URL.git"

echo ""
echo "Step 4: Verifying remote..."
git remote -v

echo ""
echo "Step 5: Renaming branch to 'main'..."
git branch -M main

echo ""
echo "Step 6: Pushing to GitHub..."
echo "⚠️  You may be prompted for your GitHub credentials"
echo ""
git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ SUCCESS! Repository uploaded to:"
    echo "   $REPO_URL"
    echo ""
    echo "Next steps:"
    echo "1. Visit $REPO_URL to verify upload"
    echo "2. Configure repository settings"
    echo "3. Create a release"
    echo ""
    echo "📚 For detailed instructions, see UPLOAD_TO_GITHUB.md"
else
    echo ""
    echo "❌ Push failed. Common issues:"
    echo "   - Repository doesn't exist on GitHub yet"
    echo "   - Wrong username"
    echo "   - Authentication required"
    echo ""
    echo "Create repository first at: https://github.com/new"
fi
