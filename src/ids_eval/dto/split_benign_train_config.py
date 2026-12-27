from pydantic import BaseModel, Field

from ids_eval.enumeration.internal_label import TargetLabel


class SplitBenignTrainConfig(BaseModel):
    benign_label: int = Field(
        default=TargetLabel.BENIGN.value,
        description="The label value that indicates benign/normal samples (default: 0)",
    )
