"""Fine-tune the saved five-track OptiLine checkpoint with Monaco added."""

from retrain_with_ellipse import main

if __name__ == "__main__":
    main(track_count=6)
