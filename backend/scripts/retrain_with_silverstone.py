"""Fine-tune the saved four-track OptiLine checkpoint with Silverstone added."""

from retrain_with_ellipse import main

if __name__ == "__main__":
    main(track_count=5)
