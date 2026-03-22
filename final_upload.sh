#!/bin/bash
# Final GitHub Upload Script - Handles all edge cases

echo "=========================================="
echo "  CUDF-TA-LIB GITHUB UPLOADER"
echo "=========================================="
echo ""

USERNAME="goki75"
REPO="cudf-ta-lib"

cd /home/goki/Desktop/ta/cudf-ta-lib

# Check if git repo
if [ ! -d ".git" ]; then
    echo "❌ Not a git repository!"
    exit 1
fi

echo "Repository: $USERNAME/$REPO"
echo "Location: $(pwd)"
echo "Commits: $(git log --oneline | wc -l)"
echo ""

# Fix remote URL (remove any embedded credentials)
git remote remove origin 2>/dev/null
git remote add origin https://github.com/$USERNAME/$REPO.git

echo "✅ Remote configured"
echo ""

# Check if user has GitHub CLI
if command -v gh &> /dev/null; then
    echo "🚀 GitHub CLI detected!"
    echo ""
    read -p "Use GitHub CLI (easiest)? [Y/n]: " use_gh
    
    if [[ $use_gh =~ ^[Yy]$ ]] || [[ -z $use_gh ]]; then
        echo ""
        echo "Checking GitHub CLI authentication..."
        
        if gh auth status &> /dev/null; then
            echo "✅ Already authenticated"
        else
            echo "🔑 Please login to GitHub..."
            gh auth login
        fi
        
        echo ""
        echo "Pushing via GitHub CLI..."
        gh repo create $USERNAME/$REPO --public --source=. --remote=origin --push 2>/dev/null || \
        git push -u origin main
        
        if [ $? -eq 0 ]; then
            echo ""
            echo "✅ SUCCESS!"
            echo "Visit: https://github.com/$USERNAME/$REPO"
            exit 0
        fi
    fi
fi

# Manual token method
echo ""
echo "📋 MANUAL TOKEN METHOD"
echo "====================="
echo ""
echo "1. Create a Personal Access Token:"
echo "   https://github.com/settings/tokens/new"
echo ""
echo "2. Settings:"
echo "   - Name: cudf-ta-lib"
echo "   - Expiration: No expiration"
echo "   - Scopes: ☑️ repo (ONLY this one)"
echo "   - Click 'Generate token'"
echo "   - COPY the entire token (it starts with 'ghp_')"
echo ""

read -s -p "3. Paste your token here: " TOKEN
echo ""

if [ -z "$TOKEN" ]; then
    echo "❌ No token entered!"
    exit 1
fi

# Validate token format
if [[ ! $TOKEN =~ ^ghp_[a-zA-Z0-9]{36,}$ ]]; then
    echo ""
    echo "⚠️  Warning: Token doesn't look like a standard GitHub token"
    echo "   It should start with 'ghp_' and be 40 characters long"
    echo "   Continuing anyway..."
    echo ""
fi

echo ""
echo "Pushing to GitHub..."
echo "This may take a moment..."
echo ""

# Push with token embedded in URL
if git push https://$USERNAME:$TOKEN@github.com/$USERNAME/$REPO.git main; then
    echo ""
    echo "✅ SUCCESS! Repository uploaded!"
    echo ""
    echo "🔗 Visit: https://github.com/$USERNAME/$REPO"
    echo ""
    echo "📊 Repository Stats:"
    echo "   - 11 commits"
    echo "   - 105 indicators"
    echo "   - 34 Python files"
    echo "   - Complete documentation"
    echo ""
    echo "⚠️  SECURITY: Removing token from remote URL..."
    git remote set-url origin https://github.com/$USERNAME/$REPO.git
    echo "✅ Token removed from configuration"
    echo ""
    echo "🎉 Done! Your repository is live on GitHub!"
    
    # Open browser (Linux)
    if command -v xdg-open &> /dev/null; then
        xdg-open https://github.com/$USERNAME/$REPO &
    fi
else
    echo ""
    echo "❌ Push failed!"
    echo ""
    echo "Common issues:"
    echo "   1. Token doesn't have 'repo' permission"
    echo "   2. Repository doesn't exist on GitHub yet"
    echo "   3. Token was copied incorrectly"
    echo "   4. Network connectivity issue"
    echo ""
    echo "🔧 Try these steps:"
    echo "   1. Create repo: https://github.com/new"
    echo "   2. Verify token: https://github.com/settings/tokens"
    echo "   3. Check docs: MANUAL_UPLOAD.md"
    echo ""
    echo "Or try SSH method:"
    echo "   ssh-keygen -t ed25519 -C 'your-email'"
    echo "   cat ~/.ssh/id_ed25519.pub"
    echo "   # Add key to: https://github.com/settings/keys"
    echo "   git remote set-url origin git@github.com:$USERNAME/$REPO.git"
    echo "   git push -u origin main"
fi
