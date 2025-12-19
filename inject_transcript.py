"""
Database Injection Script - FIXED VERSION
==========================================
Inject Test Transcript với đúng format TranscriptSegment
"""

import sqlite3
import uuid
import json
from datetime import datetime
import os
import sys

def find_database_path():
    """Tìm database path của Meetily"""
    app_name = "com.meetily.ai"
    
    if sys.platform == "win32":
        app_data = os.getenv('APPDATA')
        db_path = os.path.join(app_data, app_name, "meeting_minutes.sqlite")
    elif sys.platform == "darwin":
        home = os.path.expanduser("~")
        db_path = os.path.join(home, "Library", "Application Support", app_name, "meeting_minutes.sqlite")
    else:
        home = os.path.expanduser("~")
        db_path = os.path.join(home, ".config", app_name, "meeting_minutes.sqlite")
    
    return db_path

def parse_transcript_to_segments(transcript_file):
    """
    Parse transcript file thành list of TranscriptSegment objects
    Format mỗi dòng: [MM:SS] Text content
    """
    segments = []
    
    with open(transcript_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    for line in lines:
        line = line.strip()
        if not line or not line.startswith('['):
            continue
        
        # Parse timestamp [MM:SS]
        try:
            end_bracket = line.index(']')
            timestamp_str = line[1:end_bracket]  # Remove [ ]
            text = line[end_bracket + 1:].strip()
            
            # Convert MM:SS to seconds for audio_start_time
            time_parts = timestamp_str.split(':')
            if len(time_parts) == 2:
                minutes = int(time_parts[0])
                seconds = int(time_parts[1])
                audio_start_time = minutes * 60 + seconds
            else:
                audio_start_time = 0
            
            # Create TranscriptSegment object
            segment = {
                "id": str(uuid.uuid4()),
                "text": text,
                "timestamp": datetime.now().isoformat(),
                "audio_start_time": float(audio_start_time),
                "audio_end_time": float(audio_start_time + 3),  # Assume 3s duration
                "duration": 3.0
            }
            segments.append(segment)
            
        except (ValueError, IndexError) as e:
            print(f"⚠️  Bỏ qua dòng không đúng format: {line[:50]}...")
            continue
    
    return segments

def inject_transcript():
    """Inject test transcript vào database"""
    
    # 1. Tìm database
    db_path = find_database_path()
    print(f"🔍 Đang tìm database tại: {db_path}")
    
    if not os.path.exists(db_path):
        print(f"\n❌ KHÔNG TÌM THẤY DATABASE!")
        print(f"Database path: {db_path}")
        print("\n💡 Có thể:")
        print("1. Bạn chưa chạy app lần nào (chưa có database)")
        print("2. Thử mở app một lần để tạo database, sau đó chạy lại script")
        return False
    
    # 2. Đọc và parse test transcript
    transcript_file = "test_transcript_hr_meeting.txt"
    if not os.path.exists(transcript_file):
        print(f"\n❌ KHÔNG TÌM THẤY FILE TRANSCRIPT!")
        print(f"Đảm bảo file '{transcript_file}' nằm cùng thư mục với script này")
        return False
    
    print(f"📖 Đang parse transcript file...")
    segments = parse_transcript_to_segments(transcript_file)
    print(f"✅ Đã parse {len(segments)} transcript segments")
    
    if len(segments) == 0:
        print("❌ Không có segment nào được parse. Kiểm tra lại format file!")
        return False
    
    # 3. Kết nối database
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        print("✅ Kết nối database thành công")
        
        # 4. Tạo meeting mới
        meeting_id = str(uuid.uuid4())
        now = datetime.now().isoformat()
        
        cursor.execute("""
            INSERT INTO meetings (id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
        """, (meeting_id, "Test Meeting - Họp Nhân Sự Q1 2024", now, now))
        
        print(f"✅ Đã tạo meeting với ID: {meeting_id}")
        
        # 5. Insert từng transcript segment
        print(f"📝 Đang insert {len(segments)} segments...")
        for idx, segment in enumerate(segments):
            cursor.execute("""
                INSERT INTO transcripts (
                    id,
                    meeting_id,
                    transcript,
                    timestamp,
                    audio_start_time,
                    audio_end_time,
                    duration
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                segment["id"],
                meeting_id,
                segment["text"],
                segment["timestamp"],
                segment["audio_start_time"],
                segment["audio_end_time"],
                segment["duration"]
            ))
            
            if (idx + 1) % 20 == 0:
                print(f"  ⏳ Đã insert {idx + 1}/{len(segments)} segments...")
        
        print(f"✅ Đã insert tất cả {len(segments)} transcript segments")
        
        # 6. Tạo full transcript text cho transcript_chunks
        full_transcript = "\n".join([f"[{int(s['audio_start_time']//60):02d}:{int(s['audio_start_time']%60):02d}] {s['text']}" for s in segments])
        
        cursor.execute("""
            INSERT INTO transcript_chunks (
                meeting_id,
                meeting_name,
                transcript_text,
                model,
                model_name,
                chunk_size,
                overlap,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (meeting_id, "Test Meeting - Họp Nhân Sự Q1 2024", 
              full_transcript, "manual", "test_injection", 40000, 1000, now))
        
        print("✅ Đã insert transcript_chunks")
        
        # 7. Commit changes
        conn.commit()
        print("\n" + "="*70)
        print("🎉 THÀNH CÔNG!")
        print("="*70)
        print(f"\n📊 Thống kê:")
        print(f"  - Meeting ID: {meeting_id}")
        print(f"  - Số transcript segments: {len(segments)}")
        print(f"  - Thời lượng: ~{int(segments[-1]['audio_end_time']//60)} phút")
        print("\n📋 HƯỚNG DẪN TIẾP THEO:")
        print("1. Mở ứng dụng Meetily")
        print("2. Tìm meeting 'Test Meeting - Họp Nhân Sự Q1 2024'")
        print("3. Click vào meeting → Xem transcript (nên hiển thị từng segment riêng)")
        print("4. Click 'Generate Summary' → Chọn template 'Biên Bản Họp - Luồng Thảo Luận'")
        print("5. Chờ đợi và xem kết quả!\n")
        
        return True
        
    except sqlite3.Error as e:
        print(f"\n❌ LỖI DATABASE: {e}")
        print("\n💡 Gợi ý:")
        print("1. Đảm bảo đã ĐÓNG ỨNG DỤNG MEETILY trước khi chạy script")
        print("2. Database có thể đang bị lock bởi app")
        return False
        
    except Exception as e:
        print(f"\n❌ LỖI: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        if conn:
            conn.close()
            print("✅ Đã đóng kết nối database")

if __name__ == "__main__":
    print("=" * 70)
    print("DATABASE INJECTION SCRIPT - FIXED VERSION")
    print("=" * 70)
    print()
    
    success = inject_transcript()
    
    if not success:
        print("\n⚠️  Script thất bại. Vui lòng kiểm tra lại các bước trên.")
        sys.exit(1)
    else:
        print("✨ Test transcript đã sẵn sàng để test template!")
        sys.exit(0)
