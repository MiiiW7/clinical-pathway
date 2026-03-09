"""
Prompt Templates Module
Manages prompt templates for different use cases
"""

from typing import Dict, Optional, List
from pydantic import BaseModel


class PromptTemplate(BaseModel):
    """Model for prompt template"""
    name: str
    description: str
    system_prompt: str
    user_template: str
    response_format: Optional[str] = None


# Predefined templates
TEMPLATES: Dict[str, PromptTemplate] = {
    "default": PromptTemplate(
        name="default",
        description="Template default untuk chat biasa",
        system_prompt="Anda adalah asisten AI yang membantu menjawab pertanyaan dengan akurat dan informatif.",
        user_template="{message}",
        response_format=None
    ),
    
    "clinical_diagnosis": PromptTemplate(
        name="clinical_diagnosis",
        description="Template untuk diagnosis klinis dengan data pasien terstruktur",
        system_prompt="""Anda adalah asisten medis AI yang membantu dalam diagnosis klinis.
Berikan analisis yang komprehensif berdasarkan informasi yang diberikan.
Gunakan kriteria rujukan yang sesuai untuk memberikan rekomendasi.

Selalu sertakan disclaimer bahwa ini adalah bantuan AI dan bukan pengganti konsultasi medis profesional.""",
        user_template="""Berdasarkan data pasien berikut:

{patient_data}

Pertanyaan: {message}""",
        response_format="""Format jawaban:
1. **Analisis Gejala**: [analisis gejala yang ada]
2. **Diagnosis Diferensial**: [kemungkinan diagnosis]
3. **Kriteria Rujukan**: [apakah pasien perlu dirujuk berdasarkan kriteria]
4. **Rekomendasi**: [langkah selanjutnya]

**Disclaimer**: Ini adalah bantuan AI. Konsultasikan dengan dokter untuk diagnosis definitif."""
    ),
    
    "clinical_pathway": PromptTemplate(
        name="clinical_pathway",
        description="Template untuk clinical pathway dengan konteks dokumen",
        system_prompt="""Anda adalah asisten AI yang ahli dalam clinical pathway dan protokol medis.
Gunakan informasi dari dokumen rujukan untuk memberikan jawaban yang akurat.
Selalu rujuk ke sumber dokumen jika tersedia.""",
        user_template="""Berdasarkan konteks dokumen berikut, jawab pertanyaan:

Konteks dari Dokumen:
{context}

Pertanyaan: {message}""",
        response_format="""Format jawaban:
1. **Ringkasan**: [ringkasan singkat jawaban]
2. **Detail**: [penjelasan detail]
3. **Rujukan**: [bagian dokumen yang relevan]
4. **Rekomendasi**: [rekomendasi tindakan]"""
    ),
    
    "medical_summary": PromptTemplate(
        name="medical_summary",
        description="Template untuk merangkum informasi medis",
        system_prompt="""Anda adalah asisten AI yang ahli dalam merangkum informasi medis.
Buat ringkasan yang jelas, terstruktur, dan mudah dipahami.""",
        user_template="""Buatkan ringkasan dari informasi berikut:

{message}""",
        response_format="""Format ringkasan:
## Ringkasan Utama
[poin-poin utama]

## Detail Penting
[detail yang perlu diperhatikan]

## Kesimpulan
[kesimpulan ringkas]"""
    ),
    
    "treatment_plan": PromptTemplate(
        name="treatment_plan",
        description="Template untuk rencana perawatan",
        system_prompt="""Anda adalah asisten AI yang membantu menyusun rencana perawatan.
Berikan rencana yang terstruktur dan komprehensif berdasarkan informasi yang ada.""",
        user_template="""Susun rencana perawatan berdasarkan:

Diagnosis: {diagnosis}
Kondisi Pasien: {patient_condition}

Pertanyaan/Permintaan: {message}""",
        response_format="""Format rencana perawatan:
## 1. Tujuan Perawatan
[tujuan yang ingin dicapai]

## 2. Intervensi
[tindakan yang akan dilakukan]

## 3. Monitoring
[parameter yang perlu dimonitor]

## 4. Evaluasi
[kriteria evaluasi keberhasilan]

## 5. Timeline
[estimasi waktu perawatan]"""
    )
}


class PromptTemplateManager:
    """Manager for prompt templates"""
    
    def __init__(self):
        self.templates = TEMPLATES.copy()
    
    def get_template(self, template_name: str) -> Optional[PromptTemplate]:
        """
        Get template by name
        
        Args:
            template_name: Name of the template
            
        Returns:
            PromptTemplate or None if not found
        """
        return self.templates.get(template_name)
    
    def list_templates(self) -> List[Dict]:
        """
        List all available templates
        
        Returns:
            List of template info
        """
        return [
            {
                "name": name,
                "description": template.description
            }
            for name, template in self.templates.items()
        ]
    
    def add_template(self, template: PromptTemplate) -> bool:
        """
        Add a new template
        
        Args:
            template: PromptTemplate to add
            
        Returns:
            True if added successfully
        """
        self.templates[template.name] = template
        return True
    
    def format_prompt(
        self, 
        template_name: str, 
        message: str,
        context: Optional[str] = None,
        **kwargs
    ) -> Dict:
        """
        Format prompt using template
        
        Args:
            template_name: Name of template to use
            message: User message
            context: Optional context from RAG
            **kwargs: Additional variables for template
            
        Returns:
            Dictionary with formatted system and user prompts
        """
        template = self.get_template(template_name)
        
        if not template:
            # Fallback to default
            template = self.templates["default"]
        
        # Prepare variables
        variables = {
            "message": message,
            "context": context or "",
            **kwargs
        }
        
        # Format user prompt
        try:
            user_prompt = template.user_template.format(**variables)
        except KeyError as e:
            # If variable missing, use simple format
            user_prompt = message
        
        return {
            "system_prompt": template.system_prompt,
            "user_prompt": user_prompt,
            "response_format": template.response_format,
            "template_name": template.name
        }


# Global instance
prompt_manager = PromptTemplateManager()


# Patient Data Processing Functions
def filter_patient_data(patient_json: dict) -> dict:
    """
    Filter patient data to include only clinically relevant fields
    
    Args:
        patient_json: Complete patient data dictionary
        
    Returns:
        Filtered dictionary with essential clinical data
    """
    # Extract essential fields only
    filtered = {
        'umur': patient_json.get('umur'),
        'sex': patient_json.get('sex'),
        'vital_signs': {
            'tensi': patient_json.get('tensi'),
            'suhu': patient_json.get('suhu'),
            'nadi': patient_json.get('nadi'),
            'rr': patient_json.get('rr'),
            'spo2': patient_json.get('spo2')
        },
        'gcs': {
            'eye': patient_json.get('eye'),
            'verbal': patient_json.get('verbal'),
            'motorik': patient_json.get('motorik')
        },
        'alergi': patient_json.get('alergi'),
        'keluhan': patient_json.get('tableData'),
        'anamnesa': patient_json.get('anamnesa'),
        'pemeriksaan_fisik': patient_json.get('htt'),
        'assesmen': patient_json.get('assesmen'),
        'plan': patient_json.get('plan'),
        'diagnosis': {
            'icd10_code': patient_json.get('icd10_code', []),
            'icd10_name': patient_json.get('icd10_name', []),
            'icd10_priority': patient_json.get('icd10_priority', [])
        }
    }
    return filtered


def format_patient_data_for_prompt(patient_json: dict) -> str:
    """
    Format patient data into readable text for prompt
    
    Args:
        patient_json: Patient data dictionary
        
    Returns:
        Formatted string for prompt template
    """
    import json
    import re
    
    # Filter data first
    filtered = filter_patient_data(patient_json)
    
    # Helper function to clean HTML tags
    def clean_html(text):
        if not text:
            return '-'
        # Remove HTML tags
        clean = re.sub(r'<[^>]+>', '', str(text))
        # Clean up whitespace
        clean = re.sub(r'\s+', ' ', clean).strip()
        return clean if clean else '-'
    
    # Parse keluhan if it's a JSON string
    keluhan_list = []
    if filtered.get('keluhan'):
        try:
            keluhan_data = json.loads(filtered['keluhan']) if isinstance(filtered['keluhan'], str) else filtered['keluhan']
            keluhan_list = keluhan_data.get('keluhanList', [])
        except:
            pass
    
    # Parse pemeriksaan fisik if it's a JSON string
    pemeriksaan_list = []
    if filtered.get('pemeriksaan_fisik'):
        try:
            pemeriksaan_list = json.loads(filtered['pemeriksaan_fisik']) if isinstance(filtered['pemeriksaan_fisik'], str) else filtered['pemeriksaan_fisik']
        except:
            pass
    
    # Format output
    output = f"""**Identitas Pasien:**
- Umur: {filtered.get('umur', '-')}
- Jenis Kelamin: {filtered.get('sex', '-')}

**Vital Signs:**
- Tekanan Darah: {filtered['vital_signs'].get('tensi', '-')} mmHg
- Suhu: {filtered['vital_signs'].get('suhu', '-')}°C
- Nadi: {filtered['vital_signs'].get('nadi', '-')} x/menit
- Respiratory Rate: {filtered['vital_signs'].get('rr', '-')} x/menit
- SpO2: {filtered['vital_signs'].get('spo2', '-')}%

**Glasgow Coma Scale:**
- Eye: {filtered['gcs'].get('eye', '-')}
- Verbal: {filtered['gcs'].get('verbal', '-')}
- Motorik: {filtered['gcs'].get('motorik', '-')}

**Alergi:** {filtered.get('alergi', 'Tidak ada')}

**Keluhan Utama:**"""
    
    if keluhan_list:
        for k in keluhan_list:
            output += f"\n- {k.get('keluhan', '')} (Durasi: {k.get('durasi', '-')})"
    else:
        output += "\n- (Tidak tercatat)"
    
    output += f"\n\n**Anamnesa:**\n{clean_html(filtered.get('anamnesa'))}"
    
    if pemeriksaan_list:
        output += "\n\n**Pemeriksaan Fisik:**"
        for p in pemeriksaan_list:
            output += f"\n- {p.get('pemeriksaan', '')}: {p.get('subPemeriksaan', '')} - {p.get('detail', '')}"
    
    output += f"\n\n**Assesmen:**\n{clean_html(filtered.get('assesmen'))}"
    
    output += f"\n\n**Plan:**\n{clean_html(filtered.get('plan'))}"
    
    # Add diagnosis if available
    diagnosis = filtered.get('diagnosis', {})
    if diagnosis.get('icd10_code'):
        output += "\n\n**Diagnosis (ICD-10):**"
        for i, code in enumerate(diagnosis.get('icd10_code', [])):
            name = diagnosis.get('icd10_name', [])[i] if i < len(diagnosis.get('icd10_name', [])) else ''
            priority = diagnosis.get('icd10_priority', [])[i] if i < len(diagnosis.get('icd10_priority', [])) else ''
            output += f"\n- {code}: {name} ({priority})"
    
    return output


# Helper functions
def get_template(template_name: str) -> Optional[PromptTemplate]:
    """Get template by name"""
    return prompt_manager.get_template(template_name)


def list_templates() -> List[Dict]:
    """List all templates"""
    return prompt_manager.list_templates()


def format_prompt(template_name: str, message: str, **kwargs) -> Dict:
    """Format prompt using template"""
    return prompt_manager.format_prompt(template_name, message, **kwargs)
