import cv2
import numpy as np
import datetime
from collections import deque
import os

class SwiftletCounter:
    def __init__(self, video_path):
        # Initialize video capture from file
        if not os.path.exists(video_path):
            print(f"Error: Video file '{video_path}' not found!")
            exit()
            
        self.cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video Info: {self.width}x{self.height}, {self.fps:.2f} FPS, {self.total_frames} frames")
        
        # Motion detection parameters
        self.min_area = 500  # Minimum contour area to be considered a swiftlet
        self.threshold = 25  # Threshold for motion detection
        
        # Create background subtractor
        self.fgbg = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
        
        # Tracking variables
        self.positions = deque(maxlen=30)  # Store recent positions (reduced for more responsive tracking)
        self.fly_in_count = 0
        self.fly_out_count = 0
        self.net_count = 0
        
        # Define entry/exit zones with a buffer to prevent false detections
        self.buffer_zone = self.width // 10  # 10% buffer zone in the middle
        self.entry_zone = (0, 0, self.width//2 - self.buffer_zone, self.height)
        self.exit_zone = (self.width//2 + self.buffer_zone, 0, self.width//2 - self.buffer_zone, self.height)
        
        # Status tracking
        self.last_direction = None
        self.last_zone = None  # Track which zone the swiftlet was last in
        self.current_frame = 0
        
        # Output video writer
        output_filename = self.generate_output_filename(video_path)
        self.setup_output_video(output_filename)
        
    def generate_output_filename(self, input_path):
        """Generate output filename with timestamp"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        return f"processed_{base_name}_{timestamp}.avi"
    
    def setup_output_video(self, output_path):
        """Setup video writer to save processed video"""
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.output_video = cv2.VideoWriter(output_path, fourcc, self.fps, (self.width, self.height))
        print(f"Output video will be saved as: {output_path}")
    
    def detect_motion(self, frame):
        # Apply background subtraction
        fgmask = self.fgbg.apply(frame)
        
        # Apply threshold to get binary image
        _, thresh = cv2.threshold(fgmask, self.threshold, 255, cv2.THRESH_BINARY)
        
        # Apply morphological operations to remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        return contours, thresh
    
    def get_current_zone(self, centroid):
        """Determine which zone the centroid is currently in"""
        x, y = centroid
        
        if x < self.entry_zone[2]:  # In entry zone
            return "entry"
        elif x > self.exit_zone[0]:  # In exit zone
            return "exit"
        else:  # In buffer zone (middle)
            return "buffer"
    
    def track_direction(self, centroid):
        current_zone = self.get_current_zone(centroid)
        direction = "unknown"
        
        if len(self.positions) > 0:
            # Calculate movement direction based on multiple previous positions
            prev_x, prev_y = self.positions[-1]
            curr_x, curr_y = centroid
            
            # Use multiple frames for more stable direction detection
            if len(self.positions) > 5:
                old_x, old_y = self.positions[-5]
                x_movement = curr_x - old_x
                y_movement = curr_y - old_y
                
                # Prioritize horizontal movement over vertical
                if abs(x_movement) > abs(y_movement) * 0.7:  # More horizontal than vertical
                    if x_movement > 5:
                        direction = "right"
                    elif x_movement < -5:
                        direction = "left"
                else:
                    # Mostly vertical movement - maintain last horizontal direction
                    direction = self.last_direction if self.last_direction else "unknown"
            else:
                # Simple direction for initial frames
                if curr_x > prev_x + 3:
                    direction = "right"
                elif curr_x < prev_x - 3:
                    direction = "left"
                else:
                    direction = self.last_direction if self.last_direction else "unknown"
            
            # Only count crossings when swiftlet moves between zones
            if current_zone != self.last_zone and self.last_zone is not None:
                if self.last_zone == "entry" and current_zone == "exit" and direction == "right":
                    self.fly_out_count += 1
                    self.net_count -= 1
                    print(f"Frame {self.current_frame}: Fly OUT detected! Total OUT: {self.fly_out_count}, Net: {self.net_count}")
                elif self.last_zone == "exit" and current_zone == "entry" and direction == "left":
                    self.fly_in_count += 1
                    self.net_count += 1
                    print(f"Frame {self.current_frame}: Fly IN detected! Total IN: {self.fly_in_count}, Net: {self.net_count}")
            
            self.last_direction = direction
            self.last_zone = current_zone
        
        # Add current position to tracking
        self.positions.append(centroid)
        
        return direction
    
    def process_video(self):
        print("Processing video file...")
        print("Press 'q' to quit, 'p' to pause, 'r' to reset counters, 's' to skip 30 frames")
        
        paused = False
        
        while True:
            if not paused:
                ret, frame = self.cap.read()
                self.current_frame += 1
                
                if not ret:
                    print("End of video reached")
                    break
                
                # Show progress
                progress = (self.current_frame / self.total_frames) * 100
                print(f"Processing: {progress:.1f}% ({self.current_frame}/{self.total_frames})", end='\r')
                
                # Convert to grayscale for motion detection
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Detect motion
                contours, motion_mask = self.detect_motion(gray)
                
                # Process detected contours
                for contour in contours:
                    if cv2.contourArea(contour) > self.min_area:
                        # Get bounding box
                        x, y, w, h = cv2.boundingRect(contour)
                        
                        # Calculate centroid
                        centroid = (x + w//2, y + h//2)
                        
                        # Track direction
                        direction = self.track_direction(centroid)
                        
                        # Draw bounding box and centroid
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.circle(frame, centroid, 4, (0, 0, 255), -1)
                        
                        # Draw direction arrow
                        if direction == "right":
                            cv2.arrowedLine(frame, centroid, (centroid[0] + 20, centroid[1]), (255, 0, 0), 2)
                        elif direction == "left":
                            cv2.arrowedLine(frame, centroid, (centroid[0] - 20, centroid[1]), (255, 0, 0), 2)
                
                # Draw entry/exit zones with buffer zone
                cv2.rectangle(frame, 
                             (self.entry_zone[0], self.entry_zone[1]), 
                             (self.entry_zone[0] + self.entry_zone[2], self.entry_zone[1] + self.entry_zone[3]), 
                             (255, 0, 0), 2)
                cv2.rectangle(frame, 
                             (self.exit_zone[0], self.exit_zone[1]), 
                             (self.exit_zone[0] + self.exit_zone[2], self.exit_zone[1] + self.exit_zone[3]), 
                             (0, 0, 255), 2)
                
                # Draw buffer zone
                cv2.rectangle(frame,
                             (self.entry_zone[2], 0),
                             (self.exit_zone[0], self.height),
                             (255, 255, 0), 1)
                
                # Add labels for zones
                cv2.putText(frame, "ENTRY", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.putText(frame, "EXIT", (self.width - 80, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, "BUFFER", (self.width//2 - 40, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
                # Display counters with net count
                cv2.putText(frame, f"Fly IN: {self.fly_in_count}", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Fly OUT: {self.fly_out_count}", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Display NET COUNT with color coding
                net_color = (0, 255, 0) if self.net_count >= 0 else (0, 0, 255)
                cv2.putText(frame, f"NET COUNT: {self.net_count}", (10, 120), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, net_color, 2)
                
                # Display frame info
                cv2.putText(frame, f"Frame: {self.current_frame}/{self.total_frames}", (10, 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Display current direction if known
                if self.last_direction:
                    cv2.putText(frame, f"Direction: {self.last_direction}", (10, 180), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Display timestamp
                timestamp = datetime.datetime.now().strftime("%d-%m-%Y %H:%M:%S")
                cv2.putText(frame, f"Processed: {timestamp}", (10, self.height - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Write to output video
                self.output_video.write(frame)
            
            # Show frames
            cv2.imshow('Swiftlet Fly Counter - Video File', frame)
            cv2.imshow('Motion Detection', motion_mask)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                print("Paused" if paused else "Resumed")
            elif key == ord('r'):
                self.fly_in_count = 0
                self.fly_out_count = 0
                self.net_count = 0
                self.positions.clear()
                self.last_direction = None
                self.last_zone = None
                print("Counters reset!")
            elif key == ord('s') and paused:
                # Skip 30 frames when paused
                skip_frames = 30
                self.current_frame += skip_frames
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
                print(f"Skipped {skip_frames} frames")
        
        # Cleanup
        self.cap.release()
        self.output_video.release()
        cv2.destroyAllWindows()
        
        # Print final results
        print(f"\n\n=== FINAL RESULTS ===")
        print(f"Fly IN: {self.fly_in_count}")
        print(f"Fly OUT: {self.fly_out_count}")
        print(f"NET COUNT: {self.net_count}")
        
        # Save results to text file
        self.save_results()
    
    def save_results(self):
        """Save counting results to a text file"""
        results_file = "counting_results.txt"
        timestamp = datetime.datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        
        with open(results_file, 'w', encoding='utf-8') as f:
            f.write("=== SWIFTLET COUNTING RESULTS ===\n")
            f.write(f"Processed on: {timestamp}\n")
            f.write(f"Total frames processed: {self.current_frame}\n")
            f.write("=" * 40 + "\n")
            f.write(f"Fly IN count: {self.fly_in_count}\n")
            f.write(f"Fly OUT count: {self.fly_out_count}\n")
            f.write(f"NET COUNT (IN - OUT): {self.net_count}\n")
            f.write("=" * 40 + "\n")
        
        print(f"Results saved to: {results_file}")

def main():
    # Specify your video file path here
    video_file = "swiftlet_video.mp4"  # Change this to your video file path
    
    # Check if file exists
    if not os.path.exists(video_file):
        print(f"Video file '{video_file}' not found!")
        print("Please update the 'video_file' variable in the main() function.")
        return
    
    counter = SwiftletCounter(video_file)
    counter.process_video()

if __name__ == "__main__":
    main()
