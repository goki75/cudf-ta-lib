#!/bin/bash
# Fix GitHub Authentication - One-time setup

echo "=========================================="
echo "  GITHUB AUTHENTICATION FIX"
echo "=========================================="
echo ""
echo "⚠️  GitHub no longer accepts passwords!"
echo "   You need a Personal Access Token (PAT)"
echo ""
echo "Step 1: Create a token at:"
echo "   https://github.com/settings/tokens"
echo ""
echo "Step 2: Click 'Generate new token (classic)'"
echo "Step 3: Check the 'repo' checkbox"
echo "Step 4: Generate and COPY the token"
echo ""

# Get token
read -s -p "Paste your Personal Access Token: " TOKEN
echo ""

if [ -z "$TOKEN" ]; then
    echo "❌ No token provided. Exiting."
    exit 1
fi

cd /home/goki/Desktop/ta/cudf-ta-lib

echo ""
echo "Configuring git with token..."

# Set remote with embedded token
git remote set-url origin https://goki75:${TOKEN}@github.com/goki75/cudf-ta-lib.git

echo ""
echo "Pushing to GitHub..."
git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ SUCCESS! Repository uploaded!"
    echo ""
    echo "Visit: https://github.com/goki75/cudf-ta-lib"
    echo ""
    echo "⚠️  IMPORTANT: For security, remove the token from URL:"
    echo "   git remote set-url origin https://github.com/goki75/cudf-ta-lib.git"
else
    echo ""
    echo "❌ Push failed."
    echo "   - Check if repository exists: https://github.com/goki75/cudf-ta-lib"
    echo "   - Verify token has 'repo' permission"
    echo "   - See FIX_GITHUB_AUTH.md for detailed instructions"
fi
