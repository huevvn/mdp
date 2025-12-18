try:
    import tkinter as tk
    TKINTER_AVAILABLE = True
except ImportError:
    TKINTER_AVAILABLE = False
import time


class RobotGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Robot Hallway MDP")
        self.root.geometry("1100x450")
        
        self.canvas = tk.Canvas(root, width=1100, height=320, bg='#F5F5F5')
        self.canvas.pack(pady=15)
        
        self.info_label = tk.Label(root, text="", font=("Arial", 14), pady=10)
        self.info_label.pack()
        
        self.positions = [150, 400, 650, 900]
        self.cell_width = 180
        self.cell_height = 140
        self.robot_radius = 28
    
    def draw_hallway(self):
        self.canvas.delete("all")
        for i, x in enumerate(self.positions):
            y = 160
            color = "#22FF00" if i == 3 else "#90E5FF"
            self.canvas.create_rectangle(
                x - self.cell_width // 2, y - self.cell_height // 2,
                x + self.cell_width // 2, y + self.cell_height // 2,
                fill=color, outline="#333333", width=3
            )
            label = "Charging Station" if i == 3 else f"State {i}"
            font_size = 14 if i == 3 else 18
            self.canvas.create_text(x, y, text=label, font=("Arial", font_size, "bold"))
    
    def draw_robot(self, state):
        x = self.positions[state]
        y = 205
        # Robot emoji
        self.canvas.create_text(
            x, y, text="🤖", font=("Arial", 24), tags="robot"
        )
    
    def animate_trajectory(self, trajectory, initial_state):
        self.draw_hallway()
        self.draw_robot(initial_state)
        self.info_label.config(
            text=f"Starting from State {initial_state}",
            font=("Arial", 14, "bold"),
            fg="#FFFF00"
        )
        self.root.update()
        time.sleep(2.0)
        
        for step, (state, action, next_state, reward) in enumerate(trajectory):
            action_text = "RIGHT" if action == 1 else "LEFT"
            arrow = "→" if action == 1 else "←"
            
            # Check if movement succeeded or failed
            if state == next_state:
                status = "ACTION FAILED - Stayed in place (20% probability)"
                color = "#DC3545"
            else:
                status = "Moved successfully (80% probability)"
                color = "#28A745"
            
            self.info_label.config(
                text=f"Step {step + 1}: Try {action_text} from State {state} → State {next_state} | {status}",
                font=("Arial", 13, "bold"),
                fg=color
            )
            
            self.canvas.delete("robot")
            self.draw_robot(next_state)
            self.root.update()
            time.sleep(2.2)
        
        total_r = sum(r for _, _, _, r in trajectory)
        self.info_label.config(
            text=f"Episode Complete! Total Reward: {total_r:+.1f} | Steps: {len(trajectory)}",
            font=("Arial", 14, "bold"),
            fg="#28A745"
        )
        self.root.update()
        time.sleep(2.5)


def visualize_episodes(trajectories, initial_states):
    if not TKINTER_AVAILABLE:
        print("\nTkinter not available. Install with: brew install python-tk")
        return
    
    try:
        # Test Tkinter availability
        test_root = tk.Tk()
        test_root.withdraw()
        test_root.destroy()
        
        root = tk.Tk()
        gui = RobotGUI(root)
        
        for traj, init_state in zip(trajectories, initial_states):
            gui.animate_trajectory(traj, init_state)
        
        gui.info_label.config(text="All episodes completed. Close window to exit.")
        root.mainloop()
    except (SystemExit, KeyboardInterrupt):
        raise
    except Exception as e:
        print(f"\nGUI Error: {e}")
        print("Tkinter version issue detected. The MDP computation completed successfully above.")
