from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("surveillance", "0003_general_surveillance_incident_types"),
    ]

    operations = [
        migrations.AddField(
            model_name="incident",
            name="evidence_image_path",
            field=models.CharField(blank=True, default="", max_length=255),
        ),
    ]
