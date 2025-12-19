"""
Switch back to Zipformer Provider
Automatically updates database to use Zipformer
"""
import sqlite3
import os
from pathlib import Path

# Database path
DB_PATH = Path.home() / "AppData" / "Roaming" / "com.meetily.ai" / "meeting_minutes.sqlite"

print("=" * 60)
print("Switch to Zipformer")
print("=" * 60)
print()

# Check if database exists
if not DB_PATH.exists():
    print(f"❌ Database not found at: {DB_PATH}")
    print()
    print("Please run the app at least once to create the database.")
    input("\nPress Enter to exit...")
    exit(1)

print(f"📁 Database: {DB_PATH}")
print()

try:
    # Connect to database
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Check current settings
    cursor.execute("SELECT provider, model FROM transcript_settings WHERE id = 1")
    current = cursor.fetchone()
    
    if current:
        print(f"Current settings:")
        print(f"  Provider: {current[0]}")
        print(f"  Model: {current[1]}")
        print()
    
    # Update to Zipformer
    cursor.execute("""
        UPDATE transcript_settings 
        SET provider = 'zipformer', 
            model = 'sherpa-onnx-zipformer-vi-2025-04-20'
        WHERE id = 1
    """)
    
    conn.commit()
    
    # Verify update
    cursor.execute("SELECT provider, model FROM transcript_settings WHERE id = 1")
    new = cursor.fetchone()
    
    print("✅ Successfully switched to Zipformer!")
    print()
    print(f"New settings:")
    print(f"  Provider: {new[0]}")
    print(f"  Model: {new[1]}")
    print()
    
    conn.close()
    
except sqlite3.Error as e:
    print(f"❌ Database error: {e}")
    exit(1)

input("\nPress Enter to exit...")
