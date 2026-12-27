"""Optional local live preview for hosts that cannot display inline images."""
import time


def show_window(render, args, parser):
    try:
        import tkinter as tk
        from PIL import ImageTk
    except ImportError:
        parser.error('Tkinter unavailable. Use --preview demo.png or the Unicode renderer.')
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        parser.error(f'Cannot open the local preview window ({exc}). Use --preview demo.png.')
    root.title("NeuralTerm | " + args.category)
    root.configure(background="#0b0c0e")
    label = tk.Label(root, bd=0, highlightthickness=0, background="#0b0c0e")
    label.pack()
    root.bind("<Escape>", lambda event: root.destroy())
    start = time.monotonic()

    def draw():
        elapsed = time.monotonic() - start if args.animate else 0
        p = args.progress / 100
        if elapsed > 0:
            p = (p + elapsed * .07 * args.speed) % 1
        photo = ImageTk.PhotoImage(render(p, elapsed*args.speed), master=root)
        label.configure(image=photo)
        label.image = photo
        if args.animate and elapsed < args.seconds:
            root.after(75, draw)

    try:
        draw()
        root.mainloop()
    except KeyboardInterrupt:
        root.destroy()


class TrainingWindow:
    """Optional live display on the caller's GUI thread, refreshed on updates."""
    def __init__(self):
        import tkinter as tk
        from PIL import ImageTk
        self.tk = tk
        self.ImageTk = ImageTk
        self.closed = False
        self.root = tk.Tk()
        self.root.title("NeuralTerm  /  Training")
        self.root.configure(background="#0b0c0e")
        self.label = tk.Label(self.root, bd=0, highlightthickness=0, background="#0b0c0e")
        self.label.pack()
        self.root.protocol('WM_DELETE_WINDOW',self.close)
        self.root.bind('<Escape>', lambda event: self.close())

    def update(self, image):
        if self.closed:
            return
        photo = self.ImageTk.PhotoImage(image, master=self.root)
        self.label.configure(image=photo)
        self.label.image = photo
        self.root.update_idletasks()
        if not self.closed:
            self.root.update()

    def close(self):
        if not self.closed:
            self.closed = True
            self.root.destroy()
