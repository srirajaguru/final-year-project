import surveillance.models
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("surveillance", "0004_incident_evidence_image_path"),
    ]

    operations = [
        migrations.AddField(
            model_name="camera",
            name="restricted_zone",
            field=models.JSONField(
                blank=True,
                default=surveillance.models.default_restricted_zone,
            ),
        ),
    ]
